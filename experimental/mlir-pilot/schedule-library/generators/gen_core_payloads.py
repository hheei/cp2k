#!/usr/bin/env python3
"""Structured MLIR payload generator for CP2K Core Pseudopotentials (Region 8).

Constructs verified MLIR IR directly via official MLIR Python bindings:
  - `core_ppl_aux_tile8`: 8-wide primitive-Gaussian-pair batched GTH local
    pseudopotential auxiliary integral kernel (`src/aobasis/ai_overlap_ppl.F:ppl_aux`).
    Computes `cc = (pi / q)^(3/2) * exp(-(sab_arg + t * f))`, `f = zetc / q`,
    polynomial derivatives `p0..p3` (`nct <= 4`), and subnormal/overflow status
    flag `ok` using shared `mlir_math_ops.ScalarMathBuilder::exp_f64`
    (<= 1 ULP, exact 0.0 for x <= -746, zero libm calls).

Compiles through the unmodified Schedule Library (`cpu_memory_bound` on
x86_avx512/x86_avx2/arm_sve and `gpu_memory` on nvidia_gpu sm_80) with zero
`memref.alloc`, zero `malloc`, and zero external libm calls.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Callable, Dict

_LIB_DIR = str(Path(__file__).resolve().parent.parent)
if _LIB_DIR not in sys.path:
    sys.path.insert(0, _LIB_DIR)

from mlir.dialects import func

from mlir_ir import (
    ConstPool,
    emit_func,
    emit_generic_1d,
    f64,
    i8,
    noalias_attr,
    run_generator_cli,
    tensor_t,
    writable_noalias_attr,
)
from mlir_math_ops import ScalarMathBuilder
from registry import CORE_PPL_BATCH


def _emit_core_ppl_aux_tile8() -> None:
    """Emit 8-wide GTH local pseudopotential auxiliary kernel `core_ppl_aux_tile8`."""
    t = tensor_t(CORE_PPL_BATCH)
    ti8 = tensor_t(CORE_PPL_BATCH, elem=i8())
    na, wna = noalias_attr(), writable_noalias_attr()
    args = [(t, na)] * 3 + [f64()] * 5 + [(t, wna)] * 6 + [(ti8, wna)]
    res_tys = [t] * 6 + [ti8]

    with emit_func(
        "core_ppl_aux_tile8", args, res_tys, pattern="mem_producer_consumer"
    ) as (entry, a):
        rho_in, t_in, sab_arg_in = a[0:3]
        zetc, c1, c2, c3, c4 = a[3:8]
        cc_out, f_out, p0_out, p1_out, p2_out, p3_out, ok_out = a[8:15]
        b = ScalarMathBuilder(ConstPool(entry))

        def _body(rho, tv, sab_arg, _occ, _of, _op0, _op1, _op2, _op3, _ook):
            q = b.add(rho, zetc)
            inv_q = b.div(b.fc(1.0), q)
            f = b.mul(zetc, inv_q)

            # Fused sab * exp(-t * f) = exp(-(sab_arg + t * f))
            x_arg = b.neg(b.fma(tv, f, sab_arg))
            e_val, is_ok = b.exp_f64(x_arg)

            # (pi / q)^(3/2) = (pi / q) * sqrt(pi / q)
            pi_ov_q = b.mul(b.fc(math.pi), inv_q)
            cc = b.mul(b.mul(pi_ov_q, b.sqrt(pi_ov_q)), e_val)

            # Polynomial derivatives polder(0..3) matching ai_overlap_ppl.F:ppl_aux
            inv_q2 = b.mul(inv_q, inv_q)
            inv_q4 = b.mul(inv_q2, inv_q2)
            inv_q6 = b.mul(inv_q4, inv_q2)

            a2 = b.mul(b.mul(b.fc(0.5), inv_q2), c2)
            a3 = b.mul(b.mul(b.fc(0.25), inv_q4), c3)
            a4 = b.mul(b.mul(b.fc(0.125), inv_q6), c4)

            rt = b.mul(rho, tv)
            r2 = b.mul(rho, rho)
            r3 = b.mul(r2, rho)
            t2 = b.mul(tv, tv)
            q2 = b.mul(q, q)
            q3 = b.mul(q2, q)
            r2t = b.mul(r2, tv)
            r2t2 = b.mul(r2, t2)
            r3t = b.mul(r3, tv)
            r3t2 = b.mul(r3, t2)
            r3t3 = b.mul(r3t2, tv)

            # polder(0)
            p0 = b.fma(a2, b.fma(b.fc(2.0), rt, b.mul(b.fc(3.0), q)), c1)
            p0_3 = b.fma(
                b.fc(4.0), r2t2, b.fma(b.fc(20.0), b.mul(rt, q), b.mul(b.fc(15.0), q2))
            )
            p0 = b.fma(a3, p0_3, p0)
            p0_4 = b.fma(
                b.fc(8.0),
                r3t3,
                b.fma(
                    b.fc(84.0),
                    b.mul(r2t2, q),
                    b.fma(b.fc(210.0), b.mul(rt, q2), b.mul(b.fc(105.0), q3)),
                ),
            )
            p0 = b.fma(a4, p0_4, p0)

            # polder(1)
            p1 = b.mul(b.mul(b.fc(-2.0), a2), rho)
            p1_3 = b.fma(b.fc(8.0), r2t, b.mul(b.fc(20.0), b.mul(rho, q)))
            p1 = b.fnma(a3, p1_3, p1)
            p1_4 = b.fma(
                b.fc(24.0),
                r3t2,
                b.fma(b.fc(168.0), b.mul(r2t, q), b.mul(b.fc(210.0), b.mul(rho, q2))),
            )
            p1 = b.fnma(a4, p1_4, p1)

            # polder(2)
            p2 = b.mul(b.mul(b.fc(8.0), a3), r2)
            p2_4 = b.fma(b.fc(48.0), r3t, b.mul(b.fc(168.0), b.mul(r2, q)))
            p2 = b.fma(a4, p2_4, p2)

            # polder(3)
            p3 = b.mul(b.mul(b.fc(-48.0), a4), r3)

            ok_i8 = b.select(is_ok, b.ic(1, "i8"), b.ic(0, "i8"))
            return [cc, f, p0, p1, p2, p3, ok_i8]

        func.ReturnOp(
            emit_generic_1d(
                [rho_in, t_in, sab_arg_in],
                [cc_out, f_out, p0_out, p1_out, p2_out, p3_out, ok_out],
                _body,
                role="mem_consumer",
            )
        )


def build_core_kernels() -> None:
    _emit_core_ppl_aux_tile8()


BUILDERS: Dict[str, Callable[[], None]] = {"core_kernels": build_core_kernels}

if __name__ == "__main__":
    run_generator_cli("Generate structured CP2K core pseudopotential MLIR payloads", BUILDERS)
