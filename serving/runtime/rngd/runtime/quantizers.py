from __future__ import annotations

from hashlib import file_digest
from pathlib import Path
from functools import cached_property
import os

import furiosa.tcl as tcl
from furiosa.torch._C import ir
from furiosa.torch._module.runnable import Runnable


DEFAULT_AOT = Path(__file__).resolve().parents[1] / "aot"
BASE_WIDTHS = (2, 4)
OPTIONAL_WIDTH = 8
OPTIONAL_WIDTHS = (1, OPTIONAL_WIDTH, 16, 32)


def quantizer_names(batch):
    rows = batch * 8
    return (
        f"table_prepare{batch}.runnable", f"table_finish{batch}.runnable",
        f"quant_amax{rows}.runnable", f"quant_scale4_{rows}.runnable",
        f"quant_scale6_{rows}.runnable", f"quant_finish{rows}.runnable",
    )


def native_manifest():
    import json
    return json.loads((SDK6_AOT/"sdk6-manifest.json").read_text())


def verify_artifacts(directory):
    manifest=native_manifest()
    widths=tuple(manifest["widths"])
    digests=manifest["sha256"]
    expected={name for width in widths for name in quantizer_names(width)}
    if 2 not in widths or expected != set(digests):
        raise ValueError("incomplete SDK6 quantizer manifest")
    for name,digest in digests.items():
        with (SDK6_AOT/name).open("rb") as f:
            if file_digest(f,"sha256").hexdigest() != digest:
                raise ValueError(f"SDK6 quantizer SHA-256 mismatch: {name}")
    return widths


def native_image(path, device):
    path = Path(path)
    image = ir.Runnable.deserialize(path.read_bytes())
    if image.expected_num_fusion != 8:
        raise ValueError(f"native SDK6 requires fusion8: {path}")
    return Runnable(image).to(device)


SDK6_AOT=Path(__file__).resolve().parents[2] / "native-build/sdk6-aot/aot"


def load_single_w2(directory, device):
    if os.environ.get("INKLING_MIDDLE_PREPARE") == "1":
        image=SDK6_AOT/"b1_w2/finish.runnable"
        import hashlib
        if hashlib.sha256(image.read_bytes()).hexdigest()!=image.with_suffix(".sha256").read_text().strip():
            raise ValueError(image)
        return (None,native_image(image,device))
    raise ValueError("SDK6 B1 requires the device middle-prepare kernel")

    folder = Path(directory) / "b1_w2"
    if not folder.exists():
        return None
    names = ("prepare.runnable", "finish.runnable")
    manifest = [line.split() for line in (folder / "SHA256SUMS").read_text().splitlines()]
    if len(manifest) != len(names) or {name for _, name in manifest} != set(names):
        raise ValueError("B1 W2 manifest must contain one prepare and one finish program")
    digests = {name: digest for digest, name in manifest}
    programs = []
    for name in names:
        with (folder / name).open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != digests[name]:
                raise ValueError(f"B1 W2 SHA-256 mismatch for {name}")
            source.seek(0)
            programs.append(Runnable(ir.Runnable.deserialize(source.read())).to(device))
    return tuple(programs)


def quantize_single_w2(capture, programs, middle):
    slots = middle.reshape(8, 1152)
    prepare, finish = programs
    scales4, inverse4, scales6, inverse6, maxima = capture.emit_runnable(
        prepare, (slots,), "w2_prepare_single")
    codes, scales = capture.emit_runnable(
        finish, (slots, scales4, inverse4, scales6, inverse6, maxima), "w2_finish_single")
    return codes.reshape(1, 8, 72, 16), scales.reshape(1, 8, 72), maxima.reshape(1, 8)


@tcl.kernel
def _concat_quantized(
    a: f8_e4[L, G, B], a_scale: f8_e4[L, G], a_max: f32[L],
    b: f8_e4[R, G, B], b_scale: f8_e4[R, G], b_max: f32[R], Rows: tcl.Axis,
) -> (f8_e4[Rows, G, B], f8_e4[Rows, G], f32[Rows]):
    tcl.static_assert(Rows.size == L.size + R.size)
    codes: f8_e4[Rows, G, B] = tcl.concat([a, b], output_axis_at=(Rows, 0))
    scales: f8_e4[Rows, G] = tcl.concat([a_scale, b_scale], output_axis_at=(Rows, 0))
    maxima: f32[Rows] = tcl.concat([a_max, b_max], output_axis_at=(Rows, 0))
    return codes, scales, maxima


class BatchQuantizers:
    def __init__(self, directory, batch, device, *, artifact_width=None):
        self.batch = batch
        self.rows = batch * 8
        self.quant_width = batch if artifact_width is None else artifact_width
        if batch < self.quant_width or batch % self.quant_width:
            raise ValueError("physical width must contain whole activation quantizer tiles")
        self.device = device

    @cached_property
    def programs(self):
        device = self.device
        directory = SDK6_AOT
        return tuple(
            Runnable(ir.Runnable.deserialize((directory / name).read_bytes())).to(device)
            for name in quantizer_names(self.quant_width)
        )

    def _input(self, cap, activation):
        prepare, finish = self.programs[:2]
        maxima = cap.emit_runnable(prepare, (activation,), "w13_quant_prepare")
        codes, scales = cap.emit_runnable(finish, (activation, *maxima), "w13_quant_finish")
        return codes, scales, maxima[-1]

    def _middle(self, cap, slots):
        amax, scale4, scale6, finish = self.programs[2:]
        maxima = cap.emit_runnable(amax, (slots,), "w2_quant_amax")
        scale4_outputs = cap.emit_runnable(scale4, maxima, "w2_quant_scale4")
        scale6_outputs = cap.emit_runnable(scale6, maxima, "w2_quant_scale6")
        operands = (slots, *scale4_outputs, *scale6_outputs, maxima[1])
        codes, scales = cap.emit_runnable(finish, operands, "w2_quant_finish")
        return codes, scales, maxima[1]

    def _run(self, cap, function, activation, rows):
        if self.quant_width == self.batch:
            return function(cap, activation)
        inputs = [function(cap, chunk) for chunk in activation.split(rows)]
        _, groups, block = inputs[0][0].shape
        while len(inputs) > 1:
            merged = []
            for first in range(0, len(inputs) - 1, 2):
                left, right = inputs[first:first + 2]
                l_rows, r_rows = left[0].shape[0], right[0].shape[0]
                axes = dict(L=l_rows, R=r_rows, G=groups, B=block, Rows=l_rows + r_rows)
                merged.append(cap.run("concat_quantized", _concat_quantized, axes, (*left, *right)))
            inputs = merged + inputs[len(merged) * 2:]
        return inputs[0]

    def input(self, cap, activation):
        return self._run(cap, self._input, activation, self.quant_width)

    def middle(self, cap, activation):
        codes, scales, maxima = self._run(cap, self._middle, activation.reshape(self.rows, 1152), self.quant_width * 8)
        return codes.reshape(self.batch, 8, 72, 16), scales.reshape(self.batch, 8, 72), maxima.reshape(self.batch, 8)
