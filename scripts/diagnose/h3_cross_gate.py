# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from MiniMaxH3DiTBlock.forward in minimax_h3_blocks.py for adjacent blocks.
"""H3_CROSS_GATE=1 (default off): native gated RMS across adjacent DiT blocks.

No kernels, hooks, parameter changes, or saved request tensors. The forward text
must match the supplied real MiniMaxH3DiTBlock.forward before installation.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import os
import textwrap
import types
from collections import namedtuple

_Pending = namedtuple('_H3CrossGatePending', 'payload')
_FORWARD_HASH = 'ac7fb9c3faf83b92c9bdbb725fe046adfd48d6e91be0c9824da791c4156295a1'


def _has_hooks(module):
    return any(getattr(module, name, None) for name in
               ('_forward_hooks', '_forward_pre_hooks', '_backward_hooks', '_backward_pre_hooks'))


def _defer(residual, gate, branch, indices):
    # The caller still owns this tuple during the next block call. A clearable
    # payload lets consume release its tensor references before attention runs.
    return _Pending([residual, gate, branch, indices])


def _check_source(source):
    if hashlib.sha256(textwrap.dedent(source).strip().encode()).hexdigest() != _FORWARD_HASH:
        raise RuntimeError('unreviewed block.forward source')


def _check_call(block, sp_seq_lens, reference_kv_state, reference_kv_compact, vdn_window):
    if (_has_hooks(block) or sp_seq_lens is not None or reference_kv_state is not None
            or reference_kv_compact or vdn_window is not None):
        raise RuntimeError('H3_CROSS_GATE incompatible call/hooks')


def _build_forwards(blocks, source, torch, rank):
    _check_source(source)
    original = blocks[0].forward.__func__
    gate_op = original.__globals__['indexed_gate']
    norm_op = original.__globals__['rms_norm_indexed_scale_shift']
    fused_op = original.__globals__['indexed_gate_rms_norm_scale_shift']
    verified = False  # Only validation status survives a call; no request tensors.

    def consume(pending, weight, shift, scale, indices, eps):
        nonlocal verified
        residual_in, gate, branch, previous_indices = pending.payload
        if previous_indices is not indices:
            raise RuntimeError('H3_CROSS_GATE indices changed between blocks')
        candidate = fused_op(residual_in, gate, branch,
                             weight, shift, scale, indices, eps)
        if not verified:
            residual = gate_op(residual_in, gate, branch, indices)
            normalized = norm_op(residual, weight, shift, scale, indices, eps)
            equal = torch.equal(candidate[0], residual) and torch.equal(candidate[1], normalized)
            print(f'H3_CROSS_GATE VERIFY rank={rank} equal={equal} shape={tuple(residual.shape)}', flush=True)
            if not equal:
                raise RuntimeError('H3_CROSS_GATE first real path bitwise mismatch')
            verified = True
        pending.payload.clear()
        return candidate

    forwards = []
    for index, block in enumerate(blocks):
        emit = gate_op if index == len(blocks) - 1 else _defer
        rewritten = _make_forward(consume, emit, norm_op, fused_op)
        functools.update_wrapper(rewritten, original)
        rewritten._h3_cross_gate = True
        forwards.append(types.MethodType(rewritten, block))
    return forwards


def _make_forward(consume, emit, norm_op, fused_op):
    def forward(self, x, *, t_emb, combined_indices, rope_table, cu_seqlens,
                max_seqlen, packed_total, num_requests=1, sp_seq_lens=None,
                video_layout=None, vsa_prefix_segments=(), reference_kv_state=None,
                reference_kv_compact=False, vdn_window=None):
        _check_call(self, sp_seq_lens, reference_kv_state, reference_kv_compact, vdn_window)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        if isinstance(x, _Pending):
            residual, h = consume(x, self.norm1.weight, shift_msa, scale_msa,
                                  combined_indices, self.norm1.variance_epsilon)
            x = None  # Release the tuple and prior gate/MLP output before attention.
        else:
            residual = x
            h = norm_op(x, self.norm1.weight, shift_msa, scale_msa,
                        combined_indices, self.norm1.variance_epsilon)
        h = self.attn(
            h, rope_table=rope_table, cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen, packed_total=packed_total,
            num_requests=num_requests, sp_seq_lens=sp_seq_lens,
            video_layout=video_layout, vsa_prefix_segments=vsa_prefix_segments,
            reference_kv_state=reference_kv_state,
            reference_kv_layer_index=self.layer_index,
            reference_kv_compact=reference_kv_compact, vdn_window=vdn_window,
        )
        x, h = fused_op(residual, gate_msa, h, self.norm2.weight, shift_mlp,
                        scale_mlp, combined_indices, self.norm2.variance_epsilon)
        residual = x
        h = self.mlp(h)
        return emit(residual, gate_mlp, h, combined_indices)
    return forward


def install(transformer, rank=0):
    if os.environ.get('H3_CROSS_GATE', '0') != '1':
        return False
    import torch
    incompatible = ('H3_DIT_NPUGRAPH', 'H3_DIT_PP2', 'H3_NORM_TILED', 'H3_GATED_NORM_OPT')
    if any(os.environ.get(name, '0') == '1' for name in incompatible):
        raise RuntimeError('H3_CROSS_GATE incompatible graph/PP/norm flag')
    if getattr(transformer, 'controlnet', None) is not None:
        raise RuntimeError('H3_CROSS_GATE controlnet is present')
    blocks = list(transformer.blocks)
    if len(blocks) < 2 or len({id(b) for b in blocks}) != len(blocks):
        raise RuntimeError('H3_CROSS_GATE requires distinct adjacent blocks')
    if all(getattr(b.forward, '_h3_cross_gate', False) for b in blocks):
        return True
    module_api = torch.nn.modules.module
    if any(getattr(module_api, name, None) for name in
           ('_global_forward_hooks', '_global_forward_pre_hooks', '_global_backward_hooks')):
        raise RuntimeError('H3_CROSS_GATE global hooks present')
    if any(_has_hooks(module) for module in blocks):
        raise RuntimeError('H3_CROSS_GATE module hooks present')
    cls = type(blocks[0])
    if cls.__name__ != 'MiniMaxH3DiTBlock':
        raise RuntimeError('H3_CROSS_GATE unsupported block class')
    source = inspect.getsource(cls.forward)
    for block in blocks:
        if type(block) is not cls or 'forward' in block.__dict__:
            raise RuntimeError('H3_CROSS_GATE mixed classes or overridden forward')
        for norm in (block.norm1, block.norm2):
            if not hasattr(norm, 'weight') or not hasattr(norm, 'variance_epsilon'):
                raise RuntimeError('H3_CROSS_GATE unsupported norm')
    forwards = _build_forwards(blocks, source, torch, rank)
    # All checks/compilation finish before any module changes.
    for block, forward in zip(blocks, forwards):
        block.forward = forward
    print(f'H3_CROSS_GATE INSTALLED rank={rank} blocks={len(blocks)} default=off', flush=True)
    return True
