from __future__ import annotations

import torch
from rowpair_storage import pack_w2


def weights(file, layer):
    prefix = f'model.llm.layers.{layer}.mlp.'

    def get(name):
        return file.get_tensor(prefix + name)

    def expert(name):
        return get('experts.' + name)

    gate, bias = get('gate.weight'), get('gate.bias')
    w13, scale13 = expert('w13_weight'), expert('w13_weight_scale')
    w2, scale2 = expert('w2_weight'), expert('w2_weight_scale')
    left, middle, tail = gate.split((1024, 1024, 256), dim=1)
    gate = torch.stack((left, middle, torch.nn.functional.pad(tail, (0, 768))))
    if layer < 20:
        amax13 = expert('w13_weight_amax')
        amax2 = expert('w2_weight_amax')
        denom13 = expert('w13_weight_outer_scale_denominator')
        denom2 = expert('w2_weight_outer_scale_denominator')
        rcp13 = torch.reciprocal(1536.0 * denom13).expand_as(amax13).contiguous()
        rcp2 = torch.reciprocal(1536.0 * denom2).expand_as(amax2).contiguous()
        import os
        if os.getenv('INK_ONE_BANK')!='1':
            w2,scale2=pack_w2(w2.view(128,2304,72,8),scale2)
        return (gate, bias, w13.view(128, 2304, 144, 8), scale13, amax13, rcp13,
                w2.view(128, 2304, 72, 8), scale2, amax2, rcp2)

    for label, scales in (('W13', scale13), ('W2', scale2)):
        smallest, largest = torch.aminmax(scales.view(torch.uint8))
        if int(smallest) == 0 or int(largest) == 255:
            raise ValueError(f'layer {layer} {label}: runner requires E8M0 codes in [1, 254]')
    return (gate, bias, w13.view(128, 2304, 72, 32), scale13,
            w2.view(128, 2304, 36, 32), scale2)
