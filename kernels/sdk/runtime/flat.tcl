def _log_sigmoid<K=8, T=2>(
    x: [T, K]/f32
) -> [T, K]/f32:
    assert K == 8
    assert T == 2
    magnitude: [T, K]/f32 = tk.Elementwise(
        %0 = read(x)
        %1 = ve.exec(abs_f %0)
        write.to([T, K]/f32)
    )
    negative: [T, K]/f32 = tk.Elementwise(
        %0 = read(magnitude)
        %1 = ve.exec(%0 * f-1.0)
        write.to([T, K]/f32)
    )
    positive: [T, K]/f32 = tk.Elementwise(
        %0 = read(negative)
        %1 = ve.exec(exp %0)
        write.to([T, K]/f32)
    )
    denominator: [T, K]/f32 = tk.Elementwise(
        %0 = read(positive)
        %1 = ve.exec(%0 + f1.0)
        write.to([T, K]/f32)
    )
    logged: [T, K]/f32 = tk.Elementwise(
        %0 = read(denominator)
        %1 = ve.exec(log %0)
        write.to([T, K]/f32)
    )
    increment: [T, K]/f32 = tk.Elementwise(
        %0 = read(denominator)
        %1 = ve.exec(%0 - f1.0)
        write.to([T, K]/f32)
    )
    correction: [T, K]/f32 = tk.Interleaving(
        %0 = read(positive)
        %1 = read(increment)
        %2 = ve.exec(%1 max_f f1.1920928955078125e-07)
        %3 = ve.exec(%0 / %2)
        write.to([T, K]/f32)
    )
    corrected: [T, K]/f32 = tk.Interleaving(
        %0 = read(logged)
        %1 = read(correction)
        %2 = ve.exec(%0 * %1)
        write.to([T, K]/f32)
    )
    stable: [T, K]/f32 = tk.Elementwise(
        %0 = read(increment)
        %1 = read(positive)
        %2 = read(corrected)
        %3 = ve.exec(if %0 > f0.0 { %2 } else { %1 })
        write.to([T, K]/f32)
    )
    nonpositive: [T, K]/f32 = tk.Elementwise(
        %0 = read(x)
        %1 = ve.exec(%0 min_f f0.0)
        write.to([T, K]/f32)
    )
    result: [T, K]/f32 = tk.Interleaving(
        %0 = read(nonpositive)
        %1 = read(stable)
        %2 = ve.exec(%0 - %1)
        write.to([T, K]/f32)
    )
    return result


def _router_sum<K=8, T=2>(
    values: [T, K]/f32
) -> [T]/f32:
    assert K == 8
    assert T == 2
    value: [T]/f32 = slice(values, K, 0)
    value_1: [T]/f32 = slice(values, K, 1)
    value_2: [T]/f32 = slice(values, K, 2)
    value_3: [T]/f32 = slice(values, K, 3)
    value_4: [T]/f32 = slice(values, K, 4)
    value_5: [T]/f32 = slice(values, K, 5)
    value_6: [T]/f32 = slice(values, K, 6)
    value_7: [T]/f32 = slice(values, K, 7)
    a: [T]/f32 = tk.Interleaving(
        %0 = read(value)
        %1 = read(value_2)
        %2 = ve.exec(%0 + %1)
        write.to([T]/f32)
    )
    b: [T]/f32 = tk.Interleaving(
        %0 = read(value_1)
        %1 = read(value_3)
        %2 = ve.exec(%0 + %1)
        write.to([T]/f32)
    )
    c: [T]/f32 = tk.Interleaving(
        %0 = read(value_4)
        %1 = read(value_6)
        %2 = ve.exec(%0 + %1)
        write.to([T]/f32)
    )
    d: [T]/f32 = tk.Interleaving(
        %0 = read(value_5)
        %1 = read(value_7)
        %2 = ve.exec(%0 + %1)
        write.to([T]/f32)
    )
    lo: [T]/f32 = tk.Interleaving(
        %0 = read(a)
        %1 = read(b)
        %2 = ve.exec(%0 + %1)
        write.to([T]/f32)
    )
    hi: [T]/f32 = tk.Interleaving(
        %0 = read(c)
        %1 = read(d)
        %2 = ve.exec(%0 + %1)
        write.to([T]/f32)
    )
    result: [T]/f32 = tk.Interleaving(
        %0 = read(lo)
        %1 = read(hi)
        %2 = ve.exec(%0 + %1)
        write.to([T]/f32)
    )
    return result


def _route_logits<E=128, K=8, T=2>(
    logits: [T, E]/f32,
    bias: [E]/f32,
    K: Axis
) -> [T, K]/f32, [T, K]/i16:
    assert E == 128
    assert K == 8
    assert T == 2
    probs: [T, E]/f32 = tk.Elementwise(
        %0 = read(logits)
        %1 = ve.exec(sigmoid %0)
        write.to([T, E]/f32)
    )
    initial: [T, E]/f32 = tk.Elementwise(
        %0 = read(probs)
        %1 = read(bias)
        %2 = ve.exec(%0 + %1)
        write.to([T, E]/f32)
    )
    ids: [E]/i32 = arange(E)
    best: [T]/f32 = tk.ReduceByVe(
        %0 = read(initial)
        %1 = ve.exec(max_f t[E] %0)
        write.to([T]/f32)
    )
    diff: [T, E]/f32 = tk.Elementwise(
        %0 = read(initial)
        %1 = read(best)
        %2 = ve.exec(%0 - %1)
        write.to([T, E]/f32)
    )
    index: [T]/i32 = tk.ReduceByVe(
        %0 = read(diff)
        %1 = read(ids)
        %2 = ve.exec(if %0 == f0.0 { %1 } else { i128 })
        %3 = ve.exec(min_i t[E] %2)
        write.to([T]/i32)
    )
    index_diff: [T, E]/i32 = tk.EinsumByVe(
        %0 = read(ids)
        %1 = read(index)
        %2 = ve.exec(%0 -_fxp_sat %1)
        write.to([T, E]/i32)
    )
    value: [T]/f32 = tk.ReduceByVe(
        %0 = read(logits)
        %1 = read(index_diff)
        %2 = ve.exec(if %1 == i0 { %0 } else { f-3.4028234663852886e+38 })
        %3 = ve.exec(max_f t[E] %2)
        write.to([T]/f32)
    )
    remaining: [T, E]/f32 = tk.Elementwise(
        %0 = read(initial)
        %1 = read(index_diff)
        %2 = ve.exec(if %1 == i0 { f-3.4028234663852886e+38 } else { %0 })
        write.to([T, E]/f32)
    )
    best_1: [T]/f32 = tk.ReduceByVe(
        %0 = read(remaining)
        %1 = ve.exec(max_f t[E] %0)
        write.to([T]/f32)
    )
    diff_1: [T, E]/f32 = tk.Elementwise(
        %0 = read(remaining)
        %1 = read(best_1)
        %2 = ve.exec(%0 - %1)
        write.to([T, E]/f32)
    )
    index_1: [T]/i32 = tk.ReduceByVe(
        %0 = read(diff_1)
        %1 = read(ids)
        %2 = ve.exec(if %0 == f0.0 { %1 } else { i128 })
        %3 = ve.exec(min_i t[E] %2)
        write.to([T]/i32)
    )
    index_diff_1: [T, E]/i32 = tk.EinsumByVe(
        %0 = read(ids)
        %1 = read(index_1)
        %2 = ve.exec(%0 -_fxp_sat %1)
        write.to([T, E]/i32)
    )
    value_1: [T]/f32 = tk.ReduceByVe(
        %0 = read(logits)
        %1 = read(index_diff_1)
        %2 = ve.exec(if %1 == i0 { %0 } else { f-3.4028234663852886e+38 })
        %3 = ve.exec(max_f t[E] %2)
        write.to([T]/f32)
    )
    remaining_1: [T, E]/f32 = tk.Elementwise(
        %0 = read(remaining)
        %1 = read(index_diff_1)
        %2 = ve.exec(if %1 == i0 { f-3.4028234663852886e+38 } else { %0 })
        write.to([T, E]/f32)
    )
    best_2: [T]/f32 = tk.ReduceByVe(
        %0 = read(remaining_1)
        %1 = ve.exec(max_f t[E] %0)
        write.to([T]/f32)
    )
    diff_2: [T, E]/f32 = tk.Elementwise(
        %0 = read(remaining_1)
        %1 = read(best_2)
        %2 = ve.exec(%0 - %1)
        write.to([T, E]/f32)
    )
    index_2: [T]/i32 = tk.ReduceByVe(
        %0 = read(diff_2)
        %1 = read(ids)
        %2 = ve.exec(if %0 == f0.0 { %1 } else { i128 })
        %3 = ve.exec(min_i t[E] %2)
        write.to([T]/i32)
    )
    index_diff_2: [T, E]/i32 = tk.EinsumByVe(
        %0 = read(ids)
        %1 = read(index_2)
        %2 = ve.exec(%0 -_fxp_sat %1)
        write.to([T, E]/i32)
    )
    value_2: [T]/f32 = tk.ReduceByVe(
        %0 = read(logits)
        %1 = read(index_diff_2)
        %2 = ve.exec(if %1 == i0 { %0 } else { f-3.4028234663852886e+38 })
        %3 = ve.exec(max_f t[E] %2)
        write.to([T]/f32)
    )
    remaining_2: [T, E]/f32 = tk.Elementwise(
        %0 = read(remaining_1)
        %1 = read(index_diff_2)
        %2 = ve.exec(if %1 == i0 { f-3.4028234663852886e+38 } else { %0 })
        write.to([T, E]/f32)
    )
    best_3: [T]/f32 = tk.ReduceByVe(
        %0 = read(remaining_2)
        %1 = ve.exec(max_f t[E] %0)
        write.to([T]/f32)
    )
    diff_3: [T, E]/f32 = tk.Elementwise(
        %0 = read(remaining_2)
        %1 = read(best_3)
        %2 = ve.exec(%0 - %1)
        write.to([T, E]/f32)
    )
    index_3: [T]/i32 = tk.ReduceByVe(
        %0 = read(diff_3)
        %1 = read(ids)
        %2 = ve.exec(if %0 == f0.0 { %1 } else { i128 })
        %3 = ve.exec(min_i t[E] %2)
        write.to([T]/i32)
    )
    index_diff_3: [T, E]/i32 = tk.EinsumByVe(
        %0 = read(ids)
        %1 = read(index_3)
        %2 = ve.exec(%0 -_fxp_sat %1)
        write.to([T, E]/i32)
    )
    value_3: [T]/f32 = tk.ReduceByVe(
        %0 = read(logits)
        %1 = read(index_diff_3)
        %2 = ve.exec(if %1 == i0 { %0 } else { f-3.4028234663852886e+38 })
        %3 = ve.exec(max_f t[E] %2)
        write.to([T]/f32)
    )
    remaining_3: [T, E]/f32 = tk.Elementwise(
        %0 = read(remaining_2)
        %1 = read(index_diff_3)
        %2 = ve.exec(if %1 == i0 { f-3.4028234663852886e+38 } else { %0 })
        write.to([T, E]/f32)
    )
    best_4: [T]/f32 = tk.ReduceByVe(
        %0 = read(remaining_3)
        %1 = ve.exec(max_f t[E] %0)
        write.to([T]/f32)
    )
    diff_4: [T, E]/f32 = tk.Elementwise(
        %0 = read(remaining_3)
        %1 = read(best_4)
        %2 = ve.exec(%0 - %1)
        write.to([T, E]/f32)
    )
    index_4: [T]/i32 = tk.ReduceByVe(
        %0 = read(diff_4)
        %1 = read(ids)
        %2 = ve.exec(if %0 == f0.0 { %1 } else { i128 })
        %3 = ve.exec(min_i t[E] %2)
        write.to([T]/i32)
    )
    index_diff_4: [T, E]/i32 = tk.EinsumByVe(
        %0 = read(ids)
        %1 = read(index_4)
        %2 = ve.exec(%0 -_fxp_sat %1)
        write.to([T, E]/i32)
    )
    value_4: [T]/f32 = tk.ReduceByVe(
        %0 = read(logits)
        %1 = read(index_diff_4)
        %2 = ve.exec(if %1 == i0 { %0 } else { f-3.4028234663852886e+38 })
        %3 = ve.exec(max_f t[E] %2)
        write.to([T]/f32)
    )
    remaining_4: [T, E]/f32 = tk.Elementwise(
        %0 = read(remaining_3)
        %1 = read(index_diff_4)
        %2 = ve.exec(if %1 == i0 { f-3.4028234663852886e+38 } else { %0 })
        write.to([T, E]/f32)
    )
    best_5: [T]/f32 = tk.ReduceByVe(
        %0 = read(remaining_4)
        %1 = ve.exec(max_f t[E] %0)
        write.to([T]/f32)
    )
    diff_5: [T, E]/f32 = tk.Elementwise(
        %0 = read(remaining_4)
        %1 = read(best_5)
        %2 = ve.exec(%0 - %1)
        write.to([T, E]/f32)
    )
    index_5: [T]/i32 = tk.ReduceByVe(
        %0 = read(diff_5)
        %1 = read(ids)
        %2 = ve.exec(if %0 == f0.0 { %1 } else { i128 })
        %3 = ve.exec(min_i t[E] %2)
        write.to([T]/i32)
    )
    index_diff_5: [T, E]/i32 = tk.EinsumByVe(
        %0 = read(ids)
        %1 = read(index_5)
        %2 = ve.exec(%0 -_fxp_sat %1)
        write.to([T, E]/i32)
    )
    value_5: [T]/f32 = tk.ReduceByVe(
        %0 = read(logits)
        %1 = read(index_diff_5)
        %2 = ve.exec(if %1 == i0 { %0 } else { f-3.4028234663852886e+38 })
        %3 = ve.exec(max_f t[E] %2)
        write.to([T]/f32)
    )
    remaining_5: [T, E]/f32 = tk.Elementwise(
        %0 = read(remaining_4)
        %1 = read(index_diff_5)
        %2 = ve.exec(if %1 == i0 { f-3.4028234663852886e+38 } else { %0 })
        write.to([T, E]/f32)
    )
    best_6: [T]/f32 = tk.ReduceByVe(
        %0 = read(remaining_5)
        %1 = ve.exec(max_f t[E] %0)
        write.to([T]/f32)
    )
    diff_6: [T, E]/f32 = tk.Elementwise(
        %0 = read(remaining_5)
        %1 = read(best_6)
        %2 = ve.exec(%0 - %1)
        write.to([T, E]/f32)
    )
    index_6: [T]/i32 = tk.ReduceByVe(
        %0 = read(diff_6)
        %1 = read(ids)
        %2 = ve.exec(if %0 == f0.0 { %1 } else { i128 })
        %3 = ve.exec(min_i t[E] %2)
        write.to([T]/i32)
    )
    index_diff_6: [T, E]/i32 = tk.EinsumByVe(
        %0 = read(ids)
        %1 = read(index_6)
        %2 = ve.exec(%0 -_fxp_sat %1)
        write.to([T, E]/i32)
    )
    value_6: [T]/f32 = tk.ReduceByVe(
        %0 = read(logits)
        %1 = read(index_diff_6)
        %2 = ve.exec(if %1 == i0 { %0 } else { f-3.4028234663852886e+38 })
        %3 = ve.exec(max_f t[E] %2)
        write.to([T]/f32)
    )
    remaining_6: [T, E]/f32 = tk.Elementwise(
        %0 = read(remaining_5)
        %1 = read(index_diff_6)
        %2 = ve.exec(if %1 == i0 { f-3.4028234663852886e+38 } else { %0 })
        write.to([T, E]/f32)
    )
    best_7: [T]/f32 = tk.ReduceByVe(
        %0 = read(remaining_6)
        %1 = ve.exec(max_f t[E] %0)
        write.to([T]/f32)
    )
    diff_7: [T, E]/f32 = tk.Elementwise(
        %0 = read(remaining_6)
        %1 = read(best_7)
        %2 = ve.exec(%0 - %1)
        write.to([T, E]/f32)
    )
    index_7: [T]/i32 = tk.ReduceByVe(
        %0 = read(diff_7)
        %1 = read(ids)
        %2 = ve.exec(if %0 == f0.0 { %1 } else { i128 })
        %3 = ve.exec(min_i t[E] %2)
        write.to([T]/i32)
    )
    index_diff_7: [T, E]/i32 = tk.EinsumByVe(
        %0 = read(ids)
        %1 = read(index_7)
        %2 = ve.exec(%0 -_fxp_sat %1)
        write.to([T, E]/i32)
    )
    value_7: [T]/f32 = tk.ReduceByVe(
        %0 = read(logits)
        %1 = read(index_diff_7)
        %2 = ve.exec(if %1 == i0 { %0 } else { f-3.4028234663852886e+38 })
        %3 = ve.exec(max_f t[E] %2)
        write.to([T]/f32)
    )
    remaining_7: [T, E]/f32 = tk.Elementwise(
        %0 = read(remaining_6)
        %1 = read(index_diff_7)
        %2 = ve.exec(if %1 == i0 { f-3.4028234663852886e+38 } else { %0 })
        write.to([T, E]/f32)
    )
    selected: [T, K]/f32 = concat([value, value_1, value_2, value_3, value_4, value_5, value_6, value_7])
    log_probs: [T, K]/f32 = _log_sigmoid<K=8, T=2>(selected)
    maximum: [T]/f32 = tk.ReduceByVe(
        %0 = read(log_probs)
        %1 = ve.exec(max_f t[K] %0)
        write.to([T]/f32)
    )
    shifted: [T, K]/f32 = tk.Elementwise(
        %0 = read(log_probs)
        %1 = read(maximum)
        %2 = ve.exec(%0 - %1)
        %3 = ve.exec(exp %2)
        write.to([T, K]/f32)
    )
    total: [T]/f32 = _router_sum<K=8, T=2>(shifted)
    log_total: [T]/f32 = tk.Elementwise(
        %0 = read(total)
        %1 = ve.exec(log %0)
        write.to([T]/f32)
    )
    logsumexp: [T]/f32 = tk.Interleaving(
        %0 = read(maximum)
        %1 = read(log_total)
        %2 = ve.exec(%0 + %1)
        write.to([T]/f32)
    )
    normalized: [T, K]/f32 = tk.Elementwise(
        %0 = read(log_probs)
        %1 = read(logsumexp)
        %2 = ve.exec(%0 - %1)
        %3 = ve.exec(exp %2)
        write.to([T, K]/f32)
    )
    scaled: [T, K]/f32 = tk.Elementwise(
        %0 = read(normalized)
        %1 = ve.exec(%0 * f8.0)
        write.to([T, K]/f32)
    )
    slot_indices: [T, K]/i32 = concat([index, index_1, index_2, index_3, index_4, index_5, index_6, index_7])
    cast_indices: [T, K]/i16 = tk.TensorOperation(
        %0 = read(slot_indices)
        write.to([T, K]/i16)
    )
    return scaled, cast_indices


def router_prepacked<C=3, D=2304, E=128, K=8, T=2, U=1024>(
    x: [T, D]/bf16,
    w: [C, E, U]/bf16,
    bias: [E]/f32,
    K: Axis
) -> [T, K]/f32, [T, K]/i16:
    assert C == 3
    assert D == 2304
    assert E == 128
    assert K == 8
    assert T == 2
    assert U == 1024
    Tail: Axis = 256
    Pad: Axis = 768
    x0: [T, U]/bf16 = slice(x, D, 0)
    x1: [T, U]/bf16 = slice(x, D, 1024)
    x2: [T, Tail]/bf16 = slice(x, D, 2048)
    zeros: [T, Pad]/bf16 = full(0.0)
    tail: [T, U]/bf16 = concat([x2, zeros])
    blocks: [T, C, U]/bf16 = concat([x0, x1, tail])
    products: [T, C, E]/f32 = tk.EinsumByDpe(
        %0 = read(blocks)
        %1 = read(w)
        %2 = dpe.exec(%0,%1 -> [T, C, E])
        write.to([T, C, E]/f32)
    )
    p0: [T, E]/f32 = slice(products, C, 0)
    p1: [T, E]/f32 = slice(products, C, 1)
    p2: [T, E]/f32 = slice(products, C, 2)
    left: [T, E]/f32 = tk.Interleaving(
        %0 = read(p0)
        %1 = read(p1)
        %2 = ve.exec(%0 + %1)
        write.to([T, E]/f32)
    )
    logits: [T, E]/f32 = tk.Interleaving(
        %0 = read(left)
        %1 = read(p2)
        %2 = ve.exec(%0 + %1)
        write.to([T, E]/f32)
    )
    scores: [T, K]/f32, ids: [T, K]/i16 = _route_logits<E=128, K=8, T=2>(logits, bias, K)
    return scores, ids


def vendor_independent<B=16, E=128, G=144, J=16, P=8, R=2304, T=1, tiles=1>(
    act: [T, J, G, B]/bf16,
    ids: [J]/i32,
    w: [E, R, G, P]/u8,
    s: [E, R, G]/f8_e4,
    w_max: [E]/f32,
    rcp: [E]/f32
) -> [T, J, R]/bf16:
    assert B == 16
    assert E == 128
    assert G == 144
    assert J == 16
    assert P == 8
    assert R == 2304
    assert T == 1
    C: Axis = 2
    Q: Axis = 8
    Outer: Axis = 1
    Inner: Axis = 2304
    Chip: Axis = 1
    index: [Chip, C, Q]/i32 = reshape(ids)
    weight: [E, R, G, B]/f4_e2 = transmute(w)
    packed: [Chip, C, Q, R, G, B]/f4_e2 = gather(weight, index, E)
    scale: [Chip, C, Q, R, G]/f8_e4 = gather(s, index, E)
    Table: Axis = 16
    look_up_tbl: [Table]/f8_e4 = vector([0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0])
    sw: [Chip, C, Q, R, G, B]/bf16 = tk.EinsumByDpe(
        %0 = read(
            packed,
            table_lookup=look_up_tbl,
        )
        %1 = read(scale)
        %2 = dpe.exec(%0,%1 -> [Chip, C, Q, R, G, B])
        write.to([Chip, C, Q, R, G, B]/bf16)
    ) @ context(
        operator = { Chip: Chip },
        population_mode = [from_output, from_input(0)]
    )
    ww: [C, Q, R, Outer, Inner]/bf16 = reshape(sw)
    aa: [T, C, Q, Outer, Inner]/bf16 = reshape(act)
    dots: [T, C, Q, R, Outer]/f32 = tk.EinsumByDpe(
        %0 = read(ww)
        %1 = read(aa)
        %2 = dpe.exec(%0,%1 -> [T, C, Q, R, Outer])
        write.to([T, C, Q, R, Outer]/f32)
    ) @ context(
        operator = { Chip: None, Cluster: C, Partitioning: [Q] },
        heuristic_hint = { broadcast_missing_partitioning_slots: true }
    )
    merged: [T, C, Q, R]/f32 = tk.ReduceByVe(
        %0 = read(dots)
        %1 = ve.exec(+ t[Outer] %0)
        write.to([T, C, Q, R]/f32)
    )
    row: [T, J, R]/f32 = reshape(merged)
    idx: [J]/i16 = tk.TensorOperation(
        %0 = read(ids)
        write.to([J]/i16)
    )
    wm: [J]/f32 = tk.TensorOperation(
        %0 = read(
            idx,
            table_lookup=w_max,
        )
        write.to([J]/f32)
    )
    reciprocal: [J]/f32 = tk.TensorOperation(
        %0 = read(
            idx,
            table_lookup=rcp,
        )
        write.to([J]/f32)
    )
    product: [J]/f32 = tk.Elementwise(
        %0 = read(wm)
        %1 = ve.exec(%0 * f1536.0)
        write.to([J]/f32)
    )
    outer: [J]/f32 = tk.Interleaving(
        %0 = read(product)
        %1 = read(reciprocal)
        %2 = ve.exec(%0 * %1)
        write.to([J]/f32)
    )
    result: [T, J, R]/bf16 = tk.Elementwise(
        %0 = read(row)
        %1 = read(outer)
        %2 = ve.exec(%0 * %1)
        write.to([T, J, R]/bf16)
    )
    return result


def swiglu_and_gamma<F=1152, K=8, T=2>(
    gate: [T, K, F]/bf16,
    up: [T, K, F]/bf16,
    scores: [T, K]/f32
) -> [T, K, F]/bf16:
    assert F == 1152
    assert K == 8
    assert T == 2
    g: [T, K, F]/f32 = tk.Elementwise(
        %0 = read(gate)
        %1 = ve.exec(%0 * f0.25)
        %2 = ve.exec(tanh %1)
        %3 = ve.exec(%2 * f4.0)
        write.to([T, K, F]/f32)
    )
    u: [T, K, F]/f32 = tk.Elementwise(
        %0 = read(up)
        %1 = ve.exec(%0 * f0.04)
        %2 = ve.exec(tanh %1)
        %3 = ve.exec(%2 * f25.0)
        write.to([T, K, F]/f32)
    )
    p: [T, K, F]/f32 = tk.Elementwise(
        %0 = read(gate)
        %1 = ve.exec(sigmoid %0)
        write.to([T, K, F]/f32)
    )
    gp: [T, K, F]/f32 = tk.Interleaving(
        %0 = read(g)
        %1 = read(p)
        %2 = ve.exec(%0 * %1)
        write.to([T, K, F]/f32)
    )
    raw: [T, K, F]/f32 = tk.Interleaving(
        %0 = read(gp)
        %1 = read(u)
        %2 = ve.exec(%0 * %1)
        write.to([T, K, F]/f32)
    )
    result: [T, K, F]/bf16 = tk.Elementwise(
        %0 = read(raw)
        %1 = read(scores)
        %2 = ve.exec(%0 * %1)
        write.to([T, K, F]/bf16)
    )
    return result


def nvfp4_swiglu<F=1152, K=8, R=2304, T=2>(
    packed: [T, K, R]/bf16,
    scores: [T, K]/f32,
    F: Axis
) -> [T, K, F]/bf16:
    assert F == 1152
    assert K == 8
    assert R == 2304
    assert T == 2
    Pair: Axis = 2
    paired: [T, K, F, Pair]/bf16 = reshape(packed)
    gate: [T, K, F]/bf16 = slice(paired, Pair, 0)
    up: [T, K, F]/bf16 = slice(paired, Pair, 1)
    _t0: [T, K, F]/bf16 = swiglu_and_gamma<F=1152, K=8, T=2>(gate, up, scores)
    return _t0


def batch_middle<F=1152, K=8, R=2304, T=2>(
    packed: [T, K, R]/bf16,
    scores: [T, K]/f32,
    F: Axis
) -> [T, K, F]/bf16:
    assert F == 1152
    assert K == 8
    assert R == 2304
    assert T == 2
    _t0: [T, K, F]/bf16 = nvfp4_swiglu<F=1152, K=8, R=2304, T=2>(packed, scores, F)
    return _t0


def vendor_independent<B=16, E=128, G=72, J=16, P=8, R=2304, T=1, tiles=1>(
    act: [T, J, G, B]/bf16,
    ids: [J]/i32,
    w: [E, R, G, P]/u8,
    s: [E, R, G]/f8_e4,
    w_max: [E]/f32,
    rcp: [E]/f32
) -> [T, J, R]/bf16:
    assert B == 16
    assert E == 128
    assert G == 72
    assert J == 16
    assert P == 8
    assert R == 2304
    assert T == 1
    C: Axis = 2
    Q: Axis = 8
    Outer: Axis = 1
    Inner: Axis = 1152
    Chip: Axis = 1
    index: [Chip, C, Q]/i32 = reshape(ids)
    weight: [E, R, G, B]/f4_e2 = transmute(w)
    packed: [Chip, C, Q, R, G, B]/f4_e2 = gather(weight, index, E)
    scale: [Chip, C, Q, R, G]/f8_e4 = gather(s, index, E)
    Table: Axis = 16
    look_up_tbl: [Table]/f8_e4 = vector([0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0])
    sw: [Chip, C, Q, R, G, B]/bf16 = tk.EinsumByDpe(
        %0 = read(
            packed,
            table_lookup=look_up_tbl,
        )
        %1 = read(scale)
        %2 = dpe.exec(%0,%1 -> [Chip, C, Q, R, G, B])
        write.to([Chip, C, Q, R, G, B]/bf16)
    ) @ context(
        operator = { Chip: Chip },
        population_mode = [from_output, from_input(0)]
    )
    ww: [C, Q, R, Outer, Inner]/bf16 = reshape(sw)
    aa: [T, C, Q, Outer, Inner]/bf16 = reshape(act)
    dots: [T, C, Q, R, Outer]/f32 = tk.EinsumByDpe(
        %0 = read(ww)
        %1 = read(aa)
        %2 = dpe.exec(%0,%1 -> [T, C, Q, R, Outer])
        write.to([T, C, Q, R, Outer]/f32)
    ) @ context(
        operator = { Chip: None, Cluster: C, Partitioning: [Q] },
        heuristic_hint = { broadcast_missing_partitioning_slots: true }
    )
    merged: [T, C, Q, R]/f32 = tk.ReduceByVe(
        %0 = read(dots)
        %1 = ve.exec(+ t[Outer] %0)
        write.to([T, C, Q, R]/f32)
    )
    row: [T, J, R]/f32 = reshape(merged)
    idx: [J]/i16 = tk.TensorOperation(
        %0 = read(ids)
        write.to([J]/i16)
    )
    wm: [J]/f32 = tk.TensorOperation(
        %0 = read(
            idx,
            table_lookup=w_max,
        )
        write.to([J]/f32)
    )
    reciprocal: [J]/f32 = tk.TensorOperation(
        %0 = read(
            idx,
            table_lookup=rcp,
        )
        write.to([J]/f32)
    )
    product: [J]/f32 = tk.Elementwise(
        %0 = read(wm)
        %1 = ve.exec(%0 * f1536.0)
        write.to([J]/f32)
    )
    outer: [J]/f32 = tk.Interleaving(
        %0 = read(product)
        %1 = read(reciprocal)
        %2 = ve.exec(%0 * %1)
        write.to([J]/f32)
    )
    result: [T, J, R]/bf16 = tk.Elementwise(
        %0 = read(row)
        %1 = read(outer)
        %2 = ve.exec(%0 * %1)
        write.to([T, J, R]/bf16)
    )
    return result


def ordered_expert_sum<D=2304, K=8, T=2>(
    projected: [T, K, D]/bf16
) -> [T, D]/bf16:
    assert D == 2304
    assert K == 8
    assert T == 2
    first: [T, D]/bf16 = slice(projected, K, 0)
    acc: [T, D]/f32 = tk.TensorOperation(
        %0 = read(
            first,
            typecast_to=f32,
        )
        write.to([T, D]/f32)
    )
    value: [T, D]/bf16 = slice(projected, K, 1)
    acc_1: [T, D]/f32 = tk.Elementwise(
        %0 = read(acc)
        %1 = read(value)
        %2 = ve.exec(%0 + %1)
        write.to([T, D]/f32)
    )
    value_1: [T, D]/bf16 = slice(projected, K, 2)
    acc_2: [T, D]/f32 = tk.Elementwise(
        %0 = read(acc_1)
        %1 = read(value_1)
        %2 = ve.exec(%0 + %1)
        write.to([T, D]/f32)
    )
    value_2: [T, D]/bf16 = slice(projected, K, 3)
    acc_3: [T, D]/f32 = tk.Elementwise(
        %0 = read(acc_2)
        %1 = read(value_2)
        %2 = ve.exec(%0 + %1)
        write.to([T, D]/f32)
    )
    value_3: [T, D]/bf16 = slice(projected, K, 4)
    acc_4: [T, D]/f32 = tk.Elementwise(
        %0 = read(acc_3)
        %1 = read(value_3)
        %2 = ve.exec(%0 + %1)
        write.to([T, D]/f32)
    )
    value_4: [T, D]/bf16 = slice(projected, K, 5)
    acc_5: [T, D]/f32 = tk.Elementwise(
        %0 = read(acc_4)
        %1 = read(value_4)
        %2 = ve.exec(%0 + %1)
        write.to([T, D]/f32)
    )
    value_5: [T, D]/bf16 = slice(projected, K, 6)
    acc_6: [T, D]/f32 = tk.Elementwise(
        %0 = read(acc_5)
        %1 = read(value_5)
        %2 = ve.exec(%0 + %1)
        write.to([T, D]/f32)
    )
    value_6: [T, D]/bf16 = slice(projected, K, 7)
    acc_7: [T, D]/f32 = tk.Elementwise(
        %0 = read(acc_6)
        %1 = read(value_6)
        %2 = ve.exec(%0 + %1)
        write.to([T, D]/f32)
    )
    result: [T, D]/bf16 = tk.TensorOperation(
        %0 = read(acc_7)
        write.to([T, D]/bf16)
    )
    return result


def rumd<B=16, Chunks=3, D=2304, E=128, F=1152, G=144, K=8, L=72, P=8, R=2304, T=2, U=1024>(
    x: [T, D]/bf16,
    gate: [Chunks, E, U]/bf16,
    bias: [E]/f32,
    w: [E, R, G, P]/u8,
    s: [E, R, G]/f8_e4,
    wm: [E]/f32,
    rcp: [E]/f32,
    w2: [E, R, L, P]/u8,
    s2: [E, R, L]/f8_e4,
    m2: [E]/f32,
    r2: [E]/f32,
    K: Axis,
    B: Axis,
    F: Axis
) -> [T, R]/bf16:
    assert B == 16
    assert Chunks == 3
    assert D == 2304
    assert E == 128
    assert F == 1152
    assert G == 144
    assert K == 8
    assert L == 72
    assert P == 8
    assert R == 2304
    assert T == 2
    assert U == 1024
    J: Axis = 16
    One: Axis = 1
    scores: [T, K]/f32, route: [T, K]/i16 = router_prepacked<C=3, D=2304, E=128, K=8, T=2, U=1024>(x, gate, bias, K)
    flat: [J]/i16 = reshape(route)
    ids: [J]/i32 = tk.TensorOperation(
        %0 = read(
            flat,
            typecast_to=i32,
        )
        write.to([J]/i32)
    )
    spread: [T, K, D]/bf16 = tk.TensorOperation(
        %0 = read(
            x,
            broadcast_to=[T, K, D],
        )
        write.to([T, K, D]/bf16)
    )
    act: [One, J, G, B]/bf16 = reshape(spread)
    upper: [One, J, R]/bf16 = vendor_independent<B=16, E=128, G=144, J=16, P=8, R=2304, T=1, tiles=1>(act, ids, w, s, wm, rcp)
    shaped: [T, K, R]/bf16 = reshape(upper)
    m: [T, K, F]/bf16 = batch_middle<F=1152, K=8, R=2304, T=2>(shaped, scores, F)
    mid: [One, J, L, B]/bf16 = reshape(m)
    lower: [One, J, R]/bf16 = vendor_independent<B=16, E=128, G=72, J=16, P=8, R=2304, T=1, tiles=1>(mid, ids, w2, s2, m2, r2)
    slots: [T, K, R]/bf16 = reshape(lower)
    _t0: [T, R]/bf16 = ordered_expert_sum<D=2304, K=8, T=2>(slots)
    return _t0