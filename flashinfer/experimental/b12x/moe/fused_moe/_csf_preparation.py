"""Prepare lossless scale blocks for ordinary native expert kernels."""

from dataclasses import replace

import torch

from b12x._lib.quant.csf_blocks import Nvfp4CompactBlockPlane
from b12x._lib.quant._csf_prepare import (
    expand_source_scales,
    prepare_csf_payload,
    validate_source,
)
from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder
from b12x.loader._csf_source import CsfSource, upload_csf_planes
from b12x.moe._shared.kernels.activations import (
    is_gated_moe_activation,
    moe_activation_w1_rows,
    normalize_w13_layout_for_activation,
)
from b12x.moe._shared.kernels.w4a8.weights import W4A8_DEFAULT_WEIGHT_PACK
from .weights import CsfBlockPlanes, Mxfp4CsfWeights, Nvfp4CsfWeights, PackedWeights


def _swap_w13_fp4_halves_inplace(w1_fp4: torch.Tensor, *, n: int) -> None:
    if not w1_fp4.is_contiguous():
        raise ValueError("w31 FC1 normalization requires contiguous w1 storage")
    w1_u8 = w1_fp4.view(torch.uint8)
    if w1_u8.dim() != 3 or int(w1_u8.shape[1]) != 2 * n:
        raise ValueError(
            f"w31 FC1 weights must be [E, 2n, K bytes]; got {tuple(w1_u8.shape)} "
            f"for n={n}"
        )
    experts = int(w1_u8.shape[0])
    per_expert = int(w1_u8.shape[1]) * int(w1_u8.shape[2])
    chunk = max(1, min(experts, (32 << 20) // max(1, per_expert)))
    for e0 in range(0, experts, chunk):
        sl = w1_u8[e0 : e0 + chunk]
        tmp = sl[:, :n].clone()
        sl[:, :n] = sl[:, n:]
        sl[:, n:] = tmp


def prepare_csf_block_weights(
    plan,
    weights,
    *,
    allocate=None,
    w4a8_weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
):
    """Apply native preparation once and retain only compressed resident scales."""
    from .planning import ActivationMode, _prepare_weights

    nvfp4 = isinstance(weights, Nvfp4CsfWeights)
    mode = plan.activation.mode
    if mode not in (
        (ActivationMode.A4, ActivationMode.A16)
        if nvfp4
        else (ActivationMode.A8, ActivationMode.A16)
    ):
        raise ValueError("CSF scales require native FP4 expert activation modes")
    if plan.activation.a16_max_tokens and not (
        mode is ActivationMode.A16 or (nvfp4 and mode is ActivationMode.A4)
    ):
        raise ValueError(
            "CSF expansion requires a uniform native scale layout per weight plan"
        )
    geometry = plan.geometry
    e, h, n = geometry.num_experts, geometry.hidden_size, geometry.intermediate_size
    quantization = "nvfp4" if nvfp4 else "mxfp4"
    group_size = 16 if nvfp4 else 32
    device = weights.packed.w13.device if nvfp4 else weights.w13.device
    sources = tuple(
        upload_csf_planes(source.planes, device)
        if isinstance(source, CsfBlockPlanes)
        else source.to(device)
        for source in (weights.w13_scales, weights.w2_scales)
    )
    w1_rows = moe_activation_w1_rows(plan.activation.nonlinearity, n)
    for source, rows, columns in zip(
        sources, (w1_rows, h), (h // group_size, n // group_size), strict=True
    ):
        if not isinstance(source, CsfSource) or (
            source.num_experts,
            source.rows,
            source.columns,
            source.quantization,
        ) != (e, rows, columns, quantization):
            raise ValueError(
                "CSF block geometry must match its native expert weight plan"
            )
    for source in sources:
        validate_source(source)
    buffers = (
        (weights.packed.w13_block_scales, weights.packed.w2_block_scales)
        if nvfp4
        else (weights.w13_scale_scratch, weights.w2_scale_scratch)
    )
    if nvfp4:
        native_weights = weights.packed
        source_outputs = buffers
    else:
        source_outputs = tuple(
            buffer.view(torch.uint8)
            .reshape(-1)[: e * rows * columns]
            .reshape(e, rows, columns)
            for buffer, rows, columns in zip(
                buffers, (w1_rows, h), (h // 32, n // 32), strict=True
            )
        )
        unit = (torch.empty if allocate is None else allocate)(
            (e,), dtype=torch.float32, device=weights.w13.device
        ).fill_(1)
        native_weights = PackedWeights(
            w13=weights.w13,
            w2=weights.w2,
            w13_block_scales=source_outputs[0],
            w2_block_scales=source_outputs[1],
            w13_global_scales=unit,
            w2_global_scales=unit,
        )
    effective_layout = normalize_w13_layout_for_activation(
        plan.activation.nonlinearity,
        plan.source.w13_layout.value,
    )
    rotation = (
        0
        if (
            plan.activation.outer_scale == "token"
            or not is_gated_moe_activation(plan.activation.nonlinearity)
        )
        else n
        if effective_layout == ("w13" if mode is ActivationMode.A16 else "w31")
        else 0
    )
    initial_planes = None
    if nvfp4 and mode is ActivationMode.A4:
        initial_planes = tuple(
            Nvfp4CompactBlockPlane(
                prepare_csf_payload(source, allocate=allocate if not rot else None)
            )
            for source, rot in zip(sources, (rotation, 0), strict=True)
        )
        Nvfp4CsfDecoder.prepare(*initial_planes, *source_outputs).decode_all(
            *source_outputs
        )
    else:
        for source, output in zip(sources, source_outputs, strict=True):
            expand_source_scales(source, output, swizzled=nvfp4)
    tables = (None, None)
    if nvfp4 and mode is ActivationMode.A16:
        from b12x.moe._shared.kernels.w4a16.prepare import (
            _nvfp4_compute_scale_factor,
            _process_nvfp4_packed_scales,
        )

        alphabet = torch.arange(
            256, dtype=torch.uint8, device=native_weights.w13.device
        ).view(torch.float8_e4m3fn)
        alphabet = (
            alphabet[:, None].expand(256, 4).contiguous().to(plan.activation.io_dtype)
        )
        tables = tuple(
            _process_nvfp4_packed_scales(
                alphabet,
                scale_factor=_nvfp4_compute_scale_factor(s, plan.activation.io_dtype),
            )
            .view(torch.uint8)[:, 0]
            .contiguous()
            for s in source_outputs
        )
    elif not nvfp4:
        if mode is ActivationMode.A16:
            from b12x.moe._shared.kernels.w4a16.prepare import (
                _E8M0_K32_BF16_MAX_SCALE_BYTE,
            )

            clamp = _E8M0_K32_BF16_MAX_SCALE_BYTE
        else:
            clamp = 247
        table = torch.arange(256, device=device).clamp_max_(clamp).to(torch.uint8)
        tables = (table, table)
    prepared = _prepare_weights(
        plan=plan,
        weights=native_weights,
        w4a8_weight_pack=w4a8_weight_pack,
        allocate=allocate,
        scale_allocate=torch.empty,
    )
    rep = prepared._impl.representation
    native = None if rep is None else rep.value
    a16 = mode is ActivationMode.A16
    destination = (
        1
        if a16
        else 0
        if nvfp4
        else 3
        if (n % 128 == 64 and getattr(native, "n64_repack", False))
        else 2
    )
    if (
        a16
        and not nvfp4
        and getattr(native, "micro_w13_scale", None) is not None
        and rotation
    ):
        raise ValueError(
            "Source-native MXFP4 CSF requires gate/up weight order for one shared scale grid"
        )
    targets = (
        (native.w13_scale, native.w2_scale)
        if a16
        else (prepared._impl.w1_blockscale, prepared._impl.w2_blockscale)
    )
    outputs = []
    for buffer, target in zip(buffers, targets, strict=True):
        if (
            not buffer.is_contiguous()
            or buffer.device != target.device
            or buffer.numel() * buffer.element_size()
            < target.numel() * target.element_size()
        ):
            raise ValueError(
                "Caller-owned CSF scale scratch must cover the prepared native layout"
            )
        output = (
            buffer.view(torch.uint8)
            .reshape(-1)[: target.numel() * target.element_size()]
            .view(target.dtype)
            .view_as(target)
        )
        output.copy_(target)
        outputs.append(output)
    if a16 or (nvfp4 and native is not None):
        if not a16 and (
            getattr(native, "w13_scale", None) is None
            or native.w13_scale.untyped_storage().data_ptr()
            != prepared._impl.w1_blockscale.untyped_storage().data_ptr()
            or getattr(native, "w2_scale", None) is None
            or native.w2_scale.untyped_storage().data_ptr()
            != prepared._impl.w2_blockscale.untyped_storage().data_ptr()
        ):
            raise ValueError(
                "Dual A4/A16 CSF requires shared native scale storage across modes"
            )
        replacements = dict(w13_scale=outputs[0], w2_scale=outputs[1])
        if getattr(native, "micro_w13_scale", None) is not None:
            replacements.update(micro_w13_scale=outputs[0], micro_w2_scale=outputs[1])
        native = replace(native, **replacements)
    elif not nvfp4:
        native = replace(native, w13_sfb=outputs[0], w2_sfb=outputs[1])
    planes = tuple(
        initial_planes[index]
        if initial_planes is not None and not rot
        else Nvfp4CompactBlockPlane(
            prepare_csf_payload(
                source,
                destination=destination,
                rotation=rot,
                value_table=table,
                group_rows=group if destination in (2, 3) else None,
                allocate=allocate,
            ),
            layout=int(a16),
        )
        for index, (source, table, rot, group) in enumerate(
            zip(sources, tables, (rotation, 0), (n, h), strict=True)
        )
    )
    decoder = Nvfp4CsfDecoder.prepare(*planes, *outputs)
    already_flipped = bool(
        plan.activation.a16_max_tokens
        and is_gated_moe_activation(plan._impl.activation)
        and plan.source.w13_layout.value == "w31"
        and plan._impl.w13_layout == "w13"
    )
    w13_normalized = False
    if nvfp4 and mode is ActivationMode.A4 and rotation:
        if not already_flipped:
            # CSF planes[0] was built with rotation=n (kernel-native [up; gate]
            # order). Normalize w1_fp4 once here so runtime _get_weight_views
            # never double-rotates expanded scales, mutates scratch_s1, or
            # flips w1_fp4 a second time after release_scale_templates / rebind.
            _swap_w13_fp4_halves_inplace(prepared._impl.w1_fp4, n=n)
            decoder.decode_all(*outputs)
        w13_normalized = True
    allow_inline = bool(
        nvfp4
        or mode is ActivationMode.A16
        or is_gated_moe_activation(plan.activation.nonlinearity)
        or (
            not nvfp4
            and mode is ActivationMode.A8
            and plan.activation.nonlinearity == "clamped_relu2"
            and n % 128 == 0
            and outputs[0].is_cuda
            and torch.cuda.get_device_capability(outputs[0].device) == (12, 1)
        )
    )
    impl_plan = replace(prepared._impl.plan, csf_inline_scales=allow_inline)
    return replace(
        prepared,
        plan=replace(prepared.plan, _impl=impl_plan),
        _impl=replace(
            prepared._impl,
            plan=impl_plan,
            representation=None if rep is None else replace(rep, value=native),
            w1_blockscale=outputs[0],
            w2_blockscale=outputs[1],
            nvfp4_csf=decoder,
            w13_normalized=w13_normalized,
        ),
    )


def prepare_online_csf_weights(
    plan,
    weights,
    scale_scratch,
    *,
    allocate=None,
    w4a8_weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
):
    """Compress native expert block scales losslessly, then prepare them as CSF.

    The GPU encoder writes the slab checkpoint encoding, so the experts follow
    the same preparation, expansion plans, and kernels as compressed checkpoint
    scales. ``scale_scratch`` supplies the two caller-owned expansion buffers;
    the prepared experts no longer reference the native block-scale tensors.
    """
    from b12x._lib.quant.csf_encode import encode_csf_source
    from ._impl import _unswizzle_block_scale_bytes

    if not isinstance(weights, PackedWeights):
        raise TypeError("online CSF compression requires native PackedWeights")
    if scale_scratch is None or len(scale_scratch) != 2:
        raise ValueError("online CSF compression requires two scale_scratch buffers")
    nvfp4 = plan.source.format.value == "modelopt_nvfp4"
    geometry = plan.geometry
    e, h, n = geometry.num_experts, geometry.hidden_size, geometry.intermediate_size
    group = 16 if nvfp4 else 32
    native = (weights.w13_block_scales, weights.w2_block_scales)
    owners = {t.untyped_storage().data_ptr() for t in native}
    if (
        any(
            not isinstance(t, torch.Tensor)
            or t.device != weights.w13.device
            or not t.is_contiguous()
            for t in scale_scratch
        )
        or len({t.untyped_storage().data_ptr() for t in scale_scratch}) != 2
        or owners & {t.untyped_storage().data_ptr() for t in scale_scratch}
    ):
        raise ValueError(
            "CSF scale scratch must be two contiguous device buffers separate from the native scales"
        )
    if not nvfp4 and any(
        t is not None and not bool(torch.all(t == 1))
        for t in (weights.w13_global_scales, weights.w2_global_scales)
    ):
        raise ValueError("MXFP4-CSF requires unit global weight scales")
    w1_rows = moe_activation_w1_rows(plan.activation.nonlinearity, n)
    sources = []
    for scales, rows, columns in zip(
        native, (w1_rows, h), (h // group, n // group), strict=True
    ):
        logical = (
            _unswizzle_block_scale_bytes(scales, rows, columns)
            if nvfp4
            else scales.view(torch.uint8).reshape(e, rows, columns).contiguous()
        )
        sources.append(
            encode_csf_source(logical, quantization="nvfp4" if nvfp4 else "mxfp4")
        )
        del logical
    inner = replace(plan, scale_compression=None)
    if nvfp4:
        compressed = Nvfp4CsfWeights(
            packed=replace(
                weights,
                w13_block_scales=scale_scratch[0],
                w2_block_scales=scale_scratch[1],
            ),
            w13_scales=sources[0],
            w2_scales=sources[1],
        )
    else:
        compressed = Mxfp4CsfWeights(
            weights.w13, weights.w2, sources[0], sources[1], *scale_scratch
        )
    prepared = prepare_csf_block_weights(
        inner,
        compressed,
        allocate=allocate,
        w4a8_weight_pack=w4a8_weight_pack,
    )
    return replace(prepared, plan=replace(prepared.plan, scale_compression="csf"))
