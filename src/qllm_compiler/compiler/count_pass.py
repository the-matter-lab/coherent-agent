"""Exact retained-register ledger for the shared integer forward program.

This is a tensor-register allocation, not a gate-lowered circuit resource
certificate. Reusable gate scratch, input registers, and compiled weights
are excluded. Each output is counted once; wire views are not allocations.
"""

from dataclasses import dataclass
import json

from ..quant_forward import forward_program


@dataclass
class CountReport:
    cfg: object
    T: int
    records: list

    def totals(self):
        arithmetic = sum(
            r["allocated_bits"] for r in self.records if r["kind"] == "arithmetic"
        )
        activation = sum(
            r["allocated_bits"] for r in self.records if r["kind"] == "activation"
        )
        return dict(
            arithmetic_record_bits=arithmetic,
            activation_record_bits=activation,
            retained_register_bits=arithmetic + activation,
            reusable_gate_scratch_qubits=None,
        )

    def by_layer(self):
        result = {}
        for r in self.records:
            layer = r["name"].split("/")[0]
            result[layer] = result.get(layer, 0) + r["allocated_bits"]
        return result

    def to_json(self, path):
        with open(path, "w") as stream:
            json.dump(
                dict(
                    config=vars(self.cfg),
                    T=self.T,
                    totals=self.totals(),
                    by_layer=self.by_layer(),
                    records=self.records,
                ),
                stream,
                indent=2,
            )


def count_forward(cfg, T):
    _, _, program = forward_program(cfg, T=T)
    return CountReport(cfg, T, program.records)


def kv_record_bits_per_token(cfg):
    return 2 * cfg.L * cfg.h * cfg.b_a
