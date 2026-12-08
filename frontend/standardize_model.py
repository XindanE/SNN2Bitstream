# This file is part of SNN2Bitstream.
# Copyright (C) 2026 Xindan Zhang, Sorbonne Université, CNRS, LIP6

# SNN2Bitstream is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# SNN2Bitstream is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

import sys
import copy
import torch
import torch.nn as nn
from collections import OrderedDict
import importlib
import argparse


def detect_structure(model):
    """Scan model modules and return flags indicating which layer types are present."""
    flags = {"has_conv": False, "has_pool": False, "has_linear": False, "has_lif": False}
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            flags["has_conv"] = True
        elif isinstance(m, (nn.AvgPool2d, nn.MaxPool2d)):
            flags["has_pool"] = True
        elif isinstance(m, nn.Linear):
            flags["has_linear"] = True
        elif _is_lif(m):
            flags["has_lif"] = True
    return flags


def _is_lif(m):
    """Return True if m is a LIF neuron (has beta + threshold but is not a model container)."""
    if not (hasattr(m, "beta") and hasattr(m, "threshold")):
        return False
    if hasattr(m, "layers") and hasattr(m, "neurons"):
        return False
    return True

_ORDERED_TYPES = (nn.Conv2d, nn.AvgPool2d, nn.MaxPool2d, nn.Linear, nn.BatchNorm2d)


def _is_ordered_layer(m):
    return isinstance(m, _ORDERED_TYPES) or _is_lif(m)


def _dummy_inputs(model, input_shape):
    """Dummy inputs to try: [1, 1, ...] (time-major), then [1, ...] (time loop inside forward)."""
    if input_shape is not None:
        shapes = [tuple(input_shape)]
    else:
        dims = []
        for m in model.modules():
            if isinstance(m, nn.Linear) and m.in_features not in dims:
                dims.append(m.in_features)
        shapes = [(d,) for d in dims]
    for shape in shapes:
        yield torch.zeros(1, 1, *shape)
        yield torch.zeros(1, *shape)


def forward_layer_order(model, input_shape):
    """Layers in the order forward() calls them (one dummy step), or None if that order cannot be traced."""
    names = {id(m): n for n, m in model.named_modules()}
    registered = [m for m in model.modules() if _is_ordered_layer(m)]
    if not registered:
        return None
    probe = copy.deepcopy(model).eval()
    probe_layers = [m for m in probe.modules() if _is_ordered_layer(m)]
    position = {id(m): i for i, m in enumerate(probe_layers)}

    calls = []
    hooks = [m.register_forward_pre_hook(lambda mod, inp: calls.append(position[id(mod)]))
             for m in probe_layers]
    reason = "no dummy input of the expected shape runs forward()"
    order = None
    try:
        for x in _dummy_inputs(model, input_shape):
            calls.clear()
            try:
                with torch.no_grad():
                    probe(x)
            except Exception as e:
                reason = f"forward() fails on a dummy input: {type(e).__name__}: {e}"
                continue
            if not calls:
                continue
            seq = list(dict.fromkeys(calls))
            reps = len(calls) // len(seq)
            if calls != seq * reps:
                reason = "a layer is called at more than one place in forward()"
                break
            order = seq
            break
    finally:
        for h in hooks:
            h.remove()
    if order is None:
        print(f"[Warn] Cannot trace the layer order from forward() ({reason}); "
              f"using the order the layers are created in __init__. Check the layer list below.")
        return None

    def parent(i):
        return names[id(registered[i])].rpartition(".")[0]

    called = set(order)
    result = []
    for i in order:
        result.append(i)
        if isinstance(registered[i], nn.BatchNorm2d):
            result += [j for j in range(len(registered)) if j not in called and j not in result
                       and isinstance(registered[j], nn.BatchNorm2d) and parent(j) == parent(i)]
    skipped = [names[id(registered[j])] for j in range(len(registered)) if j not in result]
    if skipped:
        print(f"[Warn] forward() does not call {', '.join(skipped)}; left out of the exported network")
    return [registered[i] for i in result]


def _apply_bn_fold_conv(conv, bns):
    """Fold one or more BatchNorm2d modules into a Conv2d weight/bias in-place."""
    eps = 1e-5
    n = len(bns)

    if n == 1:
        bn = bns[0]
        gamma = bn.weight.data if bn.weight is not None else torch.ones(bn.num_features)
        beta_bn = bn.bias.data if bn.bias is not None else torch.zeros(bn.num_features)
        mean = bn.running_mean
        var = bn.running_var
    else:
        # BatchNormTT2d: fold by averaging the BNs.
        print(f"[Warn] Folding {n} BNs (BatchNormTT2d) by averaging - approximate, may affect accuracy")
        gamma = torch.stack([bn.weight.data if bn.weight is not None else torch.ones(bn.num_features) for bn in bns]).mean(0)
        beta_bn = torch.stack([bn.bias.data if bn.bias is not None else torch.zeros(bn.num_features) for bn in bns]).mean(0)
        mean = torch.stack([bn.running_mean for bn in bns]).mean(0)
        var = torch.stack([bn.running_var for bn in bns]).mean(0)

    # gamma * (x - mean) / sqrt(var + eps)
    scale = gamma / torch.sqrt(var + eps)
    conv.weight.data = conv.weight.data * scale.view(-1, 1, 1, 1)
    if conv.bias is not None:
        conv.bias.data = (conv.bias.data - mean) * scale + beta_bn
    else:
        conv.bias = nn.Parameter((-mean) * scale + beta_bn)


def _fold_bn_into_model(model, modules=None):
    """Walk model modules (or the given forward-ordered list) and fold all BatchNorm2d layers into preceding Conv2d in-place."""
    prev_conv = None
    pending_bns = []
    folded_count = 0

    def _try_fold():
        nonlocal prev_conv, folded_count
        if prev_conv is not None and pending_bns:
            if all(bn.num_features == prev_conv.out_channels for bn in pending_bns):
                _apply_bn_fold_conv(prev_conv, pending_bns)
                n = len(pending_bns)
                print(f"[Info] Folded {'BN' if n == 1 else f'{n} BN(s)'} into Conv2d(out_ch={prev_conv.out_channels})")
                folded_count += n
            else:
                print(f"[Warn] Skipping BN fold: num_features mismatch "
                      f"(BN={pending_bns[0].num_features}, Conv out_ch={prev_conv.out_channels})")
        pending_bns.clear()

    for m in (model.modules() if modules is None else modules):
        if isinstance(m, nn.Conv2d):
            _try_fold()
            prev_conv = m
        elif isinstance(m, nn.BatchNorm2d):
            if prev_conv is not None:
                pending_bns.append(m)
        elif isinstance(m, nn.Linear) or _is_lif(m):
            _try_fold()
            if isinstance(m, nn.Linear):
                prev_conv = None

    _try_fold()

    if folded_count > 0:
        print(f"[Info] Total BN modules folded: {folded_count}")
    return folded_count


def _per_tensor_int_weight(name, scale, zero_point, signed=True):
    """True if an imported weight quantization fits the hardware (one scale per layer, zero point 0, signed).
    Otherwise warn: the layer is then quantized post-training from its float weights, as for any float layer."""
    if scale.numel() != 1:
        print(f"[Warn] {name}: {scale.numel()} weight scales (per-channel quantization); the generated hardware "
              f"uses one weight scale per layer, so this layer is re-quantized per tensor from its float weights.")
        return False
    if bool((zero_point != 0).any()) or not signed:
        print(f"[Warn] {name}: weight zero point is not 0; the generated hardware expects symmetric signed "
              f"weights, so this layer is re-quantized from its float weights.")
        return False
    return True


def _import_quantized_layers(model):
    """Find layers whose integer weights were already chosen by a quantization library and keep those integers.

    Brevitas QuantConv2d/QuantLinear (subclasses of nn.Conv2d/nn.Linear): the weights the model actually uses come from
    quant_weight(). torch.ao converted int8 layers (torch.ao.nn.quantized Conv2d/Linear) are not nn.Conv2d/nn.Linear:
    each is replaced by the float layer with the same dequantized weights, so the layer walk below sees it.
    Each such layer gets ._import_quant = (dequantized weight, scale, bit width); returns how many were found.
    """
    try:
        import torch.ao.nn.quantized as aoq
        ao_types = (aoq.Conv2d, aoq.Linear)
    except ImportError:
        ao_types = ()
    found = 0
    for parent in list(model.modules()):
        for child_name, m in list(parent.named_children()):
            name = f"{type(m).__name__} '{child_name}'"
            if isinstance(m, (nn.Conv2d, nn.Linear)) and callable(getattr(m, "quant_weight", None)):
                qw = m.quant_weight()
                scale, zp = qw.scale.detach().flatten(), qw.zero_point.detach().flatten()
                if _per_tensor_int_weight(name, scale, zp, bool(qw.signed)):
                    m._import_quant = (qw.value.detach().cpu().float(), float(scale), int(round(float(qw.bit_width))))
                    found += 1
            elif ao_types and isinstance(m, ao_types):
                qt = m.weight()
                keep = (_per_tensor_int_weight(name, torch.zeros(2), torch.zeros(1))
                        if qt.qscheme() not in (torch.per_tensor_affine, torch.per_tensor_symmetric) else
                        _per_tensor_int_weight(name, torch.tensor([qt.q_scale()]), torch.tensor([qt.q_zero_point()]),
                                               qt.dtype == torch.qint8))
                bias = m.bias()
                if isinstance(m, aoq.Conv2d):
                    f = nn.Conv2d(m.in_channels, m.out_channels, m.kernel_size, stride=m.stride, padding=m.padding,
                                  dilation=m.dilation, groups=m.groups, bias=bias is not None)
                else:
                    f = nn.Linear(m.in_features, m.out_features, bias=bias is not None)
                with torch.no_grad():
                    f.weight.copy_(qt.dequantize())
                    if bias is not None:
                        f.bias.copy_(bias.detach())
                if keep:
                    f._import_quant = (qt.dequantize().cpu(), float(qt.q_scale()), 8)
                    found += 1
                setattr(parent, child_name, f)
    return found


def _load_ao_quantized_state_dict(model, sd):
    """Load a torch.ao converted state_dict into the float model it came from.

    Converted int8 layers save a quantized weight: Linear under '<name>._packed_params._packed_params'
    (weight, bias), Conv2d under '<name>.weight' / '<name>.bias'. Each is written into the matching float
    nn.Linear/nn.Conv2d (dequantized) with ._import_quant set; the remaining float entries load as usual.
    Returns the number of layers whose integers are kept, None if sd has no quantized tensors.
    """
    if not any(torch.is_tensor(v) and v.is_quantized for v in sd.values()) and \
            not any(k.endswith("._packed_params._packed_params") for k in sd):
        return None
    used, found, loaded = set(), 0, set()
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and f"{name}._packed_params._packed_params" in sd:
            qw, bias = sd[f"{name}._packed_params._packed_params"][:2]
            used.update(k for k in sd if k.startswith(f"{name}."))
        elif isinstance(m, nn.Conv2d) and torch.is_tensor(sd.get(f"{name}.weight")) and sd[f"{name}.weight"].is_quantized:
            qw, bias = sd[f"{name}.weight"], sd.get(f"{name}.bias")
            used.update(k for k in sd if k.startswith(f"{name}."))
        else:
            continue
        label = f"{type(m).__name__} '{name}'"
        keep = (_per_tensor_int_weight(label, torch.zeros(2), torch.zeros(1))
                if qw.qscheme() not in (torch.per_tensor_affine, torch.per_tensor_symmetric) else
                _per_tensor_int_weight(label, torch.tensor([qw.q_scale()]), torch.tensor([qw.q_zero_point()]),
                                       qw.dtype == torch.qint8))
        with torch.no_grad():
            m.weight.copy_(qw.dequantize())
            if bias is not None and m.bias is not None:
                m.bias.copy_(bias.detach().float())
        if keep:
            m._import_quant = (qw.dequantize().cpu(), float(qw.q_scale()), 8)
            found += 1
        loaded.add(name)
    # QuantStub/observer state (scale, zero_point, ...) has no float counterpart: skip it
    rest = {k: v for k, v in sd.items() if k not in used and not (torch.is_tensor(v) and v.is_quantized)
            and not k.endswith((".scale", ".zero_point"))}
    missing, unexpected = model.load_state_dict(rest, strict=False)
    missing = [k for k in missing if not any(k.startswith(n + ".") for n in loaded)]
    if missing or unexpected:
        raise SystemExit(f"[Error] converted state_dict does not match the model: missing {missing}, "
                         f"unexpected {unexpected}")
    return found


def _layer_weight(m, prefix, imported):
    """Weight to save for layer m; for an imported quantized layer also records its scale under the export prefix."""
    if hasattr(m, "_import_quant") and imported is not None:
        w, scale, bits = m._import_quant
        imported[f"{prefix}_weight_scale"] = scale
        imported[f"{prefix}_weight_symmetric"] = True
        imported[f"{prefix}_weight_zero_point"] = 0
        return w
    return m.weight.detach().cpu()


def _layer_bits(m):
    """Weight bit width of an imported quantized layer, else the ._bitwidth set by the model (None if neither)."""
    return m._import_quant[2] if hasattr(m, "_import_quant") else getattr(m, "_bitwidth", None)


def _bits_entry(m):
    """{"bitwidth": n} when the weight bit width of a conv layer is known, else {} (float conv layers keep their layer_defs)."""
    b = _layer_bits(m)
    return {} if b is None else {"bitwidth": b}


def standardize_state_dict(model, input_shape, modules=None, imported=None):
    """Walk model modules and produce a standardized state_dict + layer_defs list.

    input_shape: (C, H, W) for CSNN models; None for FCN models.
    modules: forward-ordered layers; None walks model.modules().
    Returns (state_dict, layer_defs).
    imported: dict to fill with the weight scales of imported quantized layers (see _import_quantized_layers).
    """
    # Template models (CSNNNet) build self.layer_defs in __init__ with correct spatial tracking. Re-deriving via model.modules() is wrong: pool_layers are registered before conv_layers, so traversal visits pools first and corrupts cur_h/cur_w before conv dims are computed. Use the pre-built layer_defs and already-standardized keys.
    if getattr(model, 'layer_defs', None):
        state_dict = OrderedDict(
            (k, v.detach().cpu()) for k, v in model.state_dict().items()
        )
        return state_dict, list(model.layer_defs)

    state_dict = OrderedDict()
    layer_defs = []

    # Pre-scan: count Linear and LIF modules to identify the last of each.
    layers = list(model.modules()) if modules is None else modules
    num_linears = sum(1 for m in layers if isinstance(m, nn.Linear))
    num_lifs    = sum(1 for m in layers if _is_lif(m))

    if input_shape is not None:
        cur_c, cur_h, cur_w = input_shape
    else:
        cur_c, cur_h, cur_w = 0, 0, 0

    # layer counters
    conv_idx      = 0
    dw_conv_idx   = 0
    pw_conv_idx   = 0
    fc_idx        = 0
    conv_lif_idx  = 0
    fc_lif_idx    = 0
    lif_idx       = 0
    linear_count  = 0

    # state flags
    in_fc_phase      = False
    expect_pointwise = False

    for m in layers:

        # Conv2d
        # out = (in + 2*padding - kernel) // stride + 1
        if isinstance(m, nn.Conv2d):
            k = m.kernel_size[0] if isinstance(m.kernel_size, tuple) else m.kernel_size
            s = m.stride[0]      if isinstance(m.stride, tuple)      else m.stride
            p = m.padding[0]     if isinstance(m.padding, tuple)     else m.padding

            is_depthwise = (m.groups > 1 and m.groups == m.in_channels)
            is_pointwise = (expect_pointwise and k == 1 and m.groups == 1)

            if is_depthwise:
                state_dict[f"dw_conv_layers.{dw_conv_idx}.weight"] = _layer_weight(m, f"dw_conv_{dw_conv_idx}", imported)
                if m.bias is not None:
                    state_dict[f"dw_conv_layers.{dw_conv_idx}.bias"] = m.bias.detach().cpu()

                out_h = (cur_h + 2 * p - k) // s + 1
                out_w = (cur_w + 2 * p - k) // s + 1
                layer_defs.append({
                    "type":        "DepthwiseConv2d",
                    "name":        f"dw_conv{dw_conv_idx + 1}",
                    **_bits_entry(m),
                    "channels":    m.in_channels,
                    "kernel_size": k,
                    "stride":      s,
                    "padding":     p,
                    "in_h":        cur_h,
                    "in_w":        cur_w,
                    "out_h":       out_h,
                    "out_w":       out_w,
                })
                cur_h, cur_w = out_h, out_w
                dw_conv_idx += 1
                expect_pointwise = True

            elif is_pointwise:
                state_dict[f"pw_conv_layers.{pw_conv_idx}.weight"] = _layer_weight(m, f"pw_conv_{pw_conv_idx}", imported)
                if m.bias is not None:
                    state_dict[f"pw_conv_layers.{pw_conv_idx}.bias"] = m.bias.detach().cpu()

                layer_defs.append({
                    "type":        "Conv2d",
                    "name":        f"pw_conv{pw_conv_idx + 1}",
                    **_bits_entry(m),
                    "in_ch":       cur_c,
                    "out_ch":      m.out_channels,
                    "kernel_size": 1,
                    "stride":      1,
                    "padding":     0,
                    "out_h":       cur_h,
                    "out_w":       cur_w,
                })
                cur_c = m.out_channels
                pw_conv_idx += 1
                expect_pointwise = False

            else:
                state_dict[f"conv_layers.{conv_idx}.weight"] = _layer_weight(m, f"conv_{conv_idx}", imported)
                if m.bias is not None:
                    state_dict[f"conv_layers.{conv_idx}.bias"] = m.bias.detach().cpu()

                out_h = (cur_h + 2 * p - k) // s + 1
                out_w = (cur_w + 2 * p - k) // s + 1
                layer_defs.append({
                    "type":        "Conv2d",
                    "name":        f"conv{conv_idx + 1}",
                    **_bits_entry(m),
                    "in_ch":       cur_c,
                    "out_ch":      m.out_channels,
                    "kernel_size": k,
                    "stride":      s,
                    "padding":     p,
                    "in_h":        cur_h,
                    "in_w":        cur_w,
                    "out_h":       out_h,
                    "out_w":       out_w,
                })
                cur_c = m.out_channels
                cur_h, cur_w = out_h, out_w
                conv_idx += 1
                expect_pointwise = False

        # Pooling
        elif isinstance(m, (nn.AvgPool2d, nn.MaxPool2d)):
            k = m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0]
            s = m.stride      if isinstance(m.stride, int)      else m.stride[0]
            if s is None:
                s = k
            p = m.padding if isinstance(m.padding, int) else m.padding[0]

            out_h = (cur_h + 2 * p - k) // s + 1
            out_w = (cur_w + 2 * p - k) // s + 1

            is_avg = isinstance(m, nn.AvgPool2d)
            layer_defs.append({
                "type":        "AvgPool2d" if is_avg else "MaxPool2d",
                "name":        f"pool{conv_idx}",
                "pool_type":   "avg" if is_avg else "max",
                "kernel_size": k,
                "stride":      s,
                "padding":     p,
                "out_h":       out_h,
                "out_w":       out_w,
            })
            cur_h, cur_w = out_h, out_w

        # Linear
        elif isinstance(m, nn.Linear):
            in_fc_phase = True
            linear_count += 1
            is_last_linear = (linear_count == num_linears)

            if is_last_linear:
                state_dict["fc_out.weight"] = _layer_weight(m, "fc_out", imported)
                if m.bias is not None:
                    state_dict["fc_out.bias"] = m.bias.detach().cpu()
                layer_defs.append({
                    "type": "Linear",
                    "name": "fc_out",
                    "in":   m.in_features,
                    "out":  m.out_features,
                    "bitwidth": _layer_bits(m),
                })
            else:
                state_dict[f"fc_layers.{fc_idx}.weight"] = _layer_weight(m, f"fc_{fc_idx}", imported)
                if m.bias is not None:
                    state_dict[f"fc_layers.{fc_idx}.bias"] = m.bias.detach().cpu()
                layer_defs.append({
                    "type": "Linear",
                    "name": f"fc{conv_idx + fc_idx + 1}",
                    "in":   m.in_features,
                    "out":  m.out_features,
                    "bitwidth": _layer_bits(m),
                })
                fc_idx += 1

        # LIF
        elif _is_lif(m):
            lif_idx += 1
            is_last_lif = (lif_idx == num_lifs)

            beta = m.beta
            thr  = m.threshold
            if torch.is_tensor(beta):
                beta = beta.detach().cpu()
            if torch.is_tensor(thr):
                thr = thr.detach().cpu()

            if in_fc_phase:
                lif_dim = layer_defs[-1].get("out", 0)
                if is_last_lif:
                    state_dict["lif_out.beta"]      = torch.as_tensor(beta)
                    state_dict["lif_out.threshold"] = torch.as_tensor(thr)
                    layer_defs.append({
                        "type":      "LIF",
                        "name":      "lif_out",
                        "in_dim":    lif_dim,
                        "out_dim":   lif_dim,
                        "threshold": float(thr),
                        "reset_mechanism": getattr(m, "reset_mechanism", "subtract"),
                    })
                else:
                    state_dict[f"fc_lif_layers.{fc_lif_idx}.beta"]      = torch.as_tensor(beta)
                    state_dict[f"fc_lif_layers.{fc_lif_idx}.threshold"] = torch.as_tensor(thr)
                    layer_defs.append({
                        "type":      "LIF",
                        "name":      f"lif_fc{conv_idx + fc_lif_idx + 1}",
                        "in_dim":    lif_dim,
                        "out_dim":   lif_dim,
                        "threshold": float(thr),
                        "reset_mechanism": getattr(m, "reset_mechanism", "subtract"),
                    })
                    fc_lif_idx += 1
            else:
                lif_dim = cur_c * cur_h * cur_w
                state_dict[f"conv_lif_layers.{conv_lif_idx}.beta"]      = torch.as_tensor(beta)
                state_dict[f"conv_lif_layers.{conv_lif_idx}.threshold"] = torch.as_tensor(thr)
                layer_defs.append({
                    "type":      "LIF",
                    "name":      f"lif_conv{conv_lif_idx + 1}",
                    "in_dim":    lif_dim,
                    "out_dim":   lif_dim,
                    "threshold": float(thr),
                    "reset_mechanism": getattr(m, "reset_mechanism", "subtract"),
                })
                conv_lif_idx += 1

    # Fix FCN layer ordering: for ModuleList-based FCN models, model.modules() visits all Linears before all LIFs, producing [L0, L1, LIF0, LIF1] instead of the correct interleaved [L0, LIF0, L1, LIF1].
    has_conv_pool = any(
        d["type"] in ("Conv2d", "DepthwiseConv2d", "AvgPool2d", "MaxPool2d")
        for d in layer_defs
    )
    if not has_conv_pool:
        linears = [d for d in layer_defs if d["type"] == "Linear"]
        lifs    = [d for d in layer_defs if d["type"] == "LIF"]
        if len(linears) == len(lifs):
            new_defs = []
            for lin, lif in zip(linears, lifs):
                lif["in_dim"]  = lin["out"]
                lif["out_dim"] = lin["out"]
                new_defs.append(lin)
                new_defs.append(lif)
            layer_defs = new_defs

    return state_dict, layer_defs

def standardize_checkpoint(model_class_path, ckpt_path, out_path,
                           model_kwargs=None, input_shape=None):
    """Load a model checkpoint, standardize it, and save to out_path.
    input_shape: (C, H, W) required for Conv2d models; None for FCN
    """
    module_name, class_name = model_class_path.rsplit(".", 1)
    try:
        mdl = importlib.import_module(module_name)
    except ImportError as e:
        raise SystemExit(f"[Error] cannot import model module '{module_name}': {e}")
    try:
        model_cls = getattr(mdl, class_name)
    except AttributeError:
        raise SystemExit(f"[Error] class '{class_name}' not found in module '{module_name}'")

    if model_kwargs:
        model = model_cls(**model_kwargs)
    else:
        model = model_cls()

    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw_ckpt, nn.Module):
        # A whole saved model (torch.save(model)), e.g. a torch.ao converted int8 model whose state_dict
        # only loads into the converted module structure.
        model = raw_ckpt
        n_ao = 0
    else:
        raw_sd = raw_ckpt
        if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
            raw_sd = raw_ckpt["state_dict"]
        n_ao = _load_ao_quantized_state_dict(model, raw_sd)
        if n_ao is None:
            model.load_state_dict(raw_sd)
    model.eval()
    n_imported = _import_quantized_layers(model) + (n_ao or 0)


    passthrough = {}
    if isinstance(raw_ckpt, dict):
        for k in ("encoding", "input_is_binary"):
            if raw_ckpt.get(k) is not None:
                passthrough[k] = raw_ckpt[k]

    structure = detect_structure(model)
    print(f"[Info] Detected structure: {structure}")

    if n_imported and any(isinstance(m, nn.BatchNorm2d) for m in model.modules()):
        raise SystemExit("[Error] The model has BatchNorm layers next to quantized layers: folding BatchNorm would "
                         "change the quantized weights. Fold BatchNorm before quantizing.")

    if structure["has_conv"] and input_shape is None:
        raise ValueError(
            "Model has Conv2d layers but input_shape was not provided. "
            "Pass input_shape as (C, H, W), e.g. (2, 34, 34)."
        )

    modules = None
    if not getattr(model, "layer_defs", None):
        modules = forward_layer_order(model, input_shape)
        registered = [m for m in model.modules() if _is_ordered_layer(m)]
        if modules is not None and [id(m) for m in modules] != [id(m) for m in registered]:
            print("[Info] Layers are read in forward() order, which differs from their order in __init__")

    if structure["has_conv"]:
        _fold_bn_into_model(model, modules)

    imported = {}
    state_dict, layer_defs = standardize_state_dict(model, input_shape, modules, imported)

    print(f"[Info] layer_defs ({len(layer_defs)} layers):")
    for i, ld in enumerate(layer_defs):
        print(f"  [{i}] {ld['type']}  {ld.get('name', '')}")

    save_dict = {"state_dict": state_dict, "layer_defs": layer_defs, **passthrough}
    if imported:
        # Same fields as a QAT checkpoint: export_ir then keeps these scales (and so the integers) instead of
        # re-quantizing; layers without an imported scale are still quantized post-training.
        save_dict["qat_scales"] = imported
        save_dict["training_meta"] = {"training_method": "QAT"}
        bits = sorted({ld["bitwidth"] for ld in layer_defs if ld.get("bitwidth")})
        print(f"[Info] Kept the integer weights of {n_imported} quantized layer(s) ({'/'.join(map(str, bits))}-bit)")
    if passthrough:
        print(f"[Info] Preserved metadata: {passthrough}")
    torch.save(save_dict, out_path)
    print(f"[Done] Saved to: {out_path}")


def main():
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="Model class path, e.g. user_model.nmnist_small.FCSNN")
    parser.add_argument("--input", required=True, help="Input checkpoint (.pth)")
    parser.add_argument("--output", required=True, help="Output path (.pth)")
    parser.add_argument("--model-kwargs", default=None,
                        help='Model constructor args as JSON, e.g. \'{"input_dim": [2,34,34]}\'')
    parser.add_argument("--input-shape", default=None,
                        help="Input shape C,H,W e.g. 2,34,34 - required for CSNN models")
    args = parser.parse_args()

    model_kwargs = json.loads(args.model_kwargs) if args.model_kwargs else None

    input_shape = None
    if args.input_shape:
        parts = [int(x.strip()) for x in args.input_shape.split(",")]
        if len(parts) != 3:
            print(f"[Error] --input-shape must be C,H,W (3 values), got {len(parts)}")
            sys.exit(1)
        input_shape = tuple(parts)

    standardize_checkpoint(args.model, args.input, args.output,
                           model_kwargs=model_kwargs, input_shape=input_shape)


if __name__ == "__main__":
    main()
