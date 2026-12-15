def grid_limit<J=8>(
    count: []/i32,
    J: Axis
) -> []/i32:
    assert J == 8
    limit: []/i32 = imp_cmd([count], [limit], fn(in count: [i32; ], out limit: [i32; ]) {
        i32 n = count[];
        i32 width = 8i32;
        i32 tail = width - 1i32;
        i32 wide = n + tail;
        limit[] = wide / width;
        return;
    })
    return limit


def vendor_independent<B=16, E=128, G=72, J=8, P=8, R=2304, T=4, tiles=1>(
    act: [T, J, G, B]/f8_e4,
    asc: [T, J, G]/f8_e4,
    maximum: [T, J]/f32,
    ids: [J]/i32,
    w: [E, R, G, P]/u8,
    s: [E, R, G]/f8_e4,
    w_max: [E]/f32,
    rcp: [E]/f32
) -> [T, J, R]/bf16:
    assert B == 16
    assert E == 128
    assert G == 72
    assert J == 8
    assert P == 8
    assert R == 2304
    assert T == 4
    C: Axis = 2
    Q: Axis = 4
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
    sa: [T, J, G, B]/bf16 = tk.Elementwise(
        %0 = read(act)
        %1 = read(asc)
        %2 = ve.exec(%0 * %1)
        write.to([T, J, G, B]/bf16)
    )
    ww: [C, Q, R, Outer, Inner]/bf16 = reshape(sw)
    aa: [T, C, Q, Outer, Inner]/bf16 = reshape(sa)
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
    product: [T, J]/f32 = tk.Elementwise(
        %0 = read(maximum)
        %1 = read(wm)
        %2 = ve.exec(%0 * %1)
        write.to([T, J]/f32)
    )
    outer: [T, J]/f32 = tk.Elementwise(
        %0 = read(product)
        %1 = read(reciprocal)
        %2 = ve.exec(%0 * %1)
        write.to([T, J]/f32)
    )
    result: [T, J, R]/bf16 = tk.Elementwise(
        %0 = read(row)
        %1 = read(outer)
        %2 = ve.exec(%0 * %1)
        write.to([T, J, R]/bf16)
    )
    return result


def ordered_expert_sum<D=2304, K=8, T=4>(
    projected: [T, K, D]/bf16
) -> [T, D]/bf16:
    assert D == 2304
    assert K == 8
    assert T == 4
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


def grid_w2_wide<B=16, E=128, G=72, J=8, K=8, N=32, P=8, R=2304, T=4, paired_lut=True>(
    activation: [T, K, G, B]/f8_e4,
    activation_scale: [T, K, G]/f8_e4,
    maximum: [T, K]/f32,
    order: [N]/i32,
    count: []/i32,
    forward: [T, K]/i32,
    reverse: [N, T]/i32,
    packed: [E, R, G, P]/u8,
    scales: [E, R, G]/f8_e4,
    w_amax: [E]/f32,
    reciprocal: [E]/f32,
    J: Axis
) -> [T, R]/bf16:
    assert B == 16
    assert E == 128
    assert G == 72
    assert J == 8
    assert K == 8
    assert N == 32
    assert P == 8
    assert R == 2304
    assert T == 4
    Chunks: Axis = 4
    InputSlots: Axis = 32
    Gather: Axis = 128
    groups: [Chunks, J]/i32 = reshape(order)
    reverse_pairs: [Chunks, J, T]/i32 = reshape(reverse)
    selection: [Chunks, T, J]/i32 = tk.TensorOperation(
        %0 = read(reverse_pairs)
        write.to([Chunks, T, J]/i32)
    )
    data: [InputSlots, G, B]/f8_e4 = reshape(activation)
    compact: [InputSlots, G]/f8_e4 = reshape(activation_scale)
    maxima: [InputSlots]/f32 = reshape(maximum)
    all_act: [Chunks, T, J, G, B]/f8_e4 = gather(data, selection, InputSlots)
    all_scale: [Chunks, T, J, G]/f8_e4 = gather(compact, selection, InputSlots)
    lookup: [Chunks, T, J]/i16 = tk.TensorOperation(
        %0 = read(selection)
        write.to([Chunks, T, J]/i16)
    )
    all_amax: [Chunks, T, J]/f32 = tk.TensorOperation(
        %0 = read(
            lookup,
            table_lookup=maxima,
        )
        write.to([Chunks, T, J]/f32)
    )
    result: [Chunks, J, T, R]/bf16 = scratchpad()
    limit: []/i32 = grid_limit<J=8>(count, J)
    result_result: [Chunks, J, T, R]/bf16 = for index in 0..limit (result_acc = result):
        ids: [J]/i32 = groups[index]
        unit_act: [T, J, G, B]/f8_e4 = all_act[index]
        unit_scale: [T, J, G]/f8_e4 = all_scale[index]
        unit_amax: [T, J]/f32 = all_amax[index]
        pair: [T, J, R]/bf16 = vendor_independent<B=16, E=128, G=72, J=8, P=8, R=2304, T=4, tiles=1>(unit_act, unit_scale, unit_amax, ids, packed, scales, w_amax, reciprocal)
        slotted: [J, T, R]/bf16 = tk.TensorOperation(
            %0 = read(pair)
            write.to([J, T, R]/bf16)
        )
        result_acc[index] = slotted
        yield result_acc;
    flat: [Gather, R]/bf16 = reshape(result)
    slots: [T, K, R]/bf16 = gather(flat, forward, Gather)
    _t0: [T, R]/bf16 = ordered_expert_sum<D=2304, K=8, T=4>(slots)
    return _t0