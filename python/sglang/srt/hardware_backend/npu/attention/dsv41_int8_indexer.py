# SPDX-License-Identifier: Apache-2.0
"""A3 V4.1 INT8 indexer compute and dispatch tables for paged C1/C2 keys."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import torch
from sgl_kernel_npu.operators import indexer as indexer_ops
from sgl_kernel_npu.operators import quant as quant_ops

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (
        DSV4NPUTokenToKVPool,
    )


def a3_index_lengths(cu_q: torch.Tensor, kv_lens: torch.Tensor, ratio: int) -> dict:
    # C2's last unpaired token is visible to neither the scorer nor the reader.
    return dict(
        cu_seqlens_q=cu_q,
        seqused_k=kv_lens // ratio,
        cmp_residual_k=kv_lens % ratio if ratio > 1 else None,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=ratio,
    )


def _visible_topk(
    indices: torch.Tensor, positions: torch.Tensor, ratio: int, capacity: int
) -> torch.Tensor:
    # Sparse MLA consumes chronological indices, with all padding at the end.
    visible = (positions.reshape(-1, 1) + 1) // ratio
    valid = (indices >= 0) & (indices < visible)
    # A3 sorts int32 on AiCPU. FP32 preserves every integer up to 2**24.
    if capacity <= 1 << 24:
        indices = indices.float()
        pad = torch.finfo(torch.float32).max
    else:
        pad = torch.iinfo(torch.int32).max
    ordered = indices.masked_fill(~valid, pad).sort(dim=-1).values
    return ordered.masked_fill(ordered == pad, -1).int()


class A3Int8Indexer:
    def __init__(
        self, *, pool: DSV4NPUTokenToKVPool, num_heads: int, head_dim: int, topk: int
    ):
        if (
            "candidate_mode"
            not in inspect.signature(indexer_ops.quant_lightning_indexer).parameters
        ):
            raise RuntimeError(
                "--indexer-kv-cache-dtype int8 on DeepSeek-V4.1 requires an A3 "
                "sgl-kernel-npu build with quant_lightning_indexer candidate modes."
            )
        self.pool = pool
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.topk = topk

    @staticmethod
    def quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # One FP16 dequantization scale per K row or per (query, head).
        data, scale = quant_ops.dynamic_quant(x.contiguous(), dst_type=torch.int8)
        return data, scale.half()

    def metadata(
        self, cu_q: torch.Tensor, kv_lens: torch.Tensor, ratios: list[int]
    ) -> dict:
        # All three modes share the same schedule for a given compression ratio.
        return {
            f"c{ratio}a_qli_metadata": indexer_ops.quant_lightning_indexer_metadata(
                self.num_heads,
                1,
                self.head_dim,
                self.topk,
                2,
                batch_size=kv_lens.shape[0],
                **a3_index_lengths(cu_q, kv_lens, ratio),
            )
            for ratio in ratios
        }

    def select(
        self, layer, query, hidden_states, positions, fm, kv_lens
    ) -> torch.Tensor:
        indexer = layer.indexer
        ratio = layer.compress_ratio
        if indexer.is_candidate_source:
            mode = dict(
                candidate_mode=1,
                candidate_topk_blocks=indexer.candidate_topk_blocks,
                candidate_block_size=indexer.candidate_block_size,
            )
        elif indexer.uses_candidates:
            mode = dict(
                candidate_mode=2,
                candidate_topk_index=fm.dsv41_candidate_blocks,
                candidate_block_size=indexer.candidate_block_size,
            )
        else:
            mode = dict(candidate_mode=3)

        q, q_scale = self.quantize(query)
        k = self.pool.get_index_k(layer.layer_id)
        k_scale = self.pool.get_index_scale(layer.layer_id).squeeze(-1)
        weights = (
            indexer.head_weights_raw(hidden_states).float() * indexer.head_weight_scale
        )
        indices, _, blocks = indexer_ops.quant_lightning_indexer(
            q,
            k,
            weights.half(),
            q_scale,
            k_scale,
            self.topk,
            2,
            metadata=fm.kernel_metadata[f"c{ratio}a_qli_metadata"],
            block_table=getattr(fm, f"c{ratio}_index_page_table").int(),
            **a3_index_lengths(fm.actual_seq_lengths_q_pa, kv_lens, ratio),
            **mode,
        )
        if indexer.is_candidate_source:
            # The consumer takes logical block IDs, not compressed row indices.
            fm.dsv41_candidate_blocks = blocks
        return _visible_topk(
            indices.view(query.shape[0], self.topk),
            positions,
            ratio,
            k.shape[0] * k.shape[1],
        )
