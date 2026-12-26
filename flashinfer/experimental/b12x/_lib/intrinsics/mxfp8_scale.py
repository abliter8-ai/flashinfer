# Copyright (c) 2025 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MXFP8 128x4 MMA scale-factor layout helpers."""

import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32

from b12x._lib.intrinsics.memory import st_global_u32


@cute.jit
def fill_scale_mma_mtail_127(
    scale_mma_base: Int64,
    tokens: Int32,
    k_tiles: Int32,
    linear_cta: Int32,
    num_ctas: Int32,
    tid: Int32,
    threads: Int32,
) -> None:
    """Fill M-tail rows ``[tokens, ceil(tokens/128)*128)`` of ``scale_mma`` with UE8M0 127.

    Active rows occupy ``local_row < (tokens & 127)`` inside the final 128-row
    MMA scale tile; tail words occupy ``local_row >= (tokens & 127)`` across all
    ``k_tiles`` 512-byte blocks. Coalesced 32-bit ``st_global_u32`` stores of
    ``0x7F7F7F7F`` cover four ``k4`` scale bytes per word and are disjoint from
    active-row writes, so no inter-CTA synchronization is required.
    """
    tail_start = tokens & Int32(127)
    if tail_start != Int32(0):
        last_tile_m = tokens >> Int32(7)
        tile_base = scale_mma_base + Int64(last_tile_m) * Int64(k_tiles) * Int64(512)
        total_words = k_tiles * Int32(128)
        word_idx = linear_cta * threads + tid
        stride = num_ctas * threads
        while word_idx < total_words:
            w = word_idx & Int32(127)
            local_row = ((w & Int32(3)) << Int32(5)) | (w >> Int32(2))
            if local_row >= tail_start:
                st_global_u32(
                    tile_base + Int64(word_idx) * Int64(4),
                    Uint32(0x7F7F7F7F),
                )
            word_idx += stride
