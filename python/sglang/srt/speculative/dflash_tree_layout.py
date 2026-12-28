# SPDX-License-Identifier: Apache-2.0
import msgspec
import torch


class DFlashTree(msgspec.Struct):
    """Batch-major tree buffers with node zero reserved for the verified root.

    Tokens, depths, parents and visibility exclude the root. Parent and link
    values use node IDs including the root. Missing links are represented by -1.
    """

    tokens: torch.Tensor
    depths: torch.Tensor
    parents: torch.Tensor
    num_nodes: torch.Tensor
    visibility: torch.Tensor
    first_child: torch.Tensor
    next_sibling: torch.Tensor

    @classmethod
    def allocate(cls, batch_size: int, budget: int, device: torch.device):
        if not 1 <= budget <= 128:
            raise ValueError("DFlash tree budget must be between 1 and 128")
        rows = (batch_size, budget)
        links = (batch_size, budget + 1)
        return cls(
            tokens=torch.empty(rows, dtype=torch.int64, device=device),
            depths=torch.empty(rows, dtype=torch.int32, device=device),
            parents=torch.empty(rows, dtype=torch.int32, device=device),
            num_nodes=torch.empty(batch_size, dtype=torch.int32, device=device),
            visibility=torch.empty(
                (batch_size, budget, budget), dtype=torch.bool, device=device
            ),
            first_child=torch.empty(links, dtype=torch.int32, device=device),
            next_sibling=torch.empty(links, dtype=torch.int32, device=device),
        )

    def batch(self, size: int):
        """Views retain their storage addresses across graph replays."""
        return DFlashTree(
            *(getattr(self, name)[:size] for name in self.__struct_fields__)
        )

    def stage_gdn(self, live):
        """Refresh captured ancestry and disable all padded rows via their counts."""
        count = live.parents.shape[0] if live is not None else 0
        if count:
            self.parents[:count].copy_(live.parents)
            self.first_child[:count].copy_(live.first_child)
            self.num_nodes[:count].copy_(live.num_nodes)
        if count < self.num_nodes.shape[0]:
            self.num_nodes[count:].zero_()

    def sampling_rows(self, tokens, positions):
        """Expose local links without copying the Ascend attention mask to the host."""
        from sglang.srt.sampling.verify_rows import VerifyRows

        return VerifyRows(
            draft_tokens=tokens,
            positions=positions,
            next_child=self.first_child,
            next_sibling=self.next_sibling,
            custom_mask=None,
            full_mask=False,
        )

    def verify_cache_locs(self, req_to_token, req_pool_indices, prefix_lens):
        """Gather virtual slots in flat node order, including the root.

        Siblings share RoPE positions but need distinct KV slots. The NPU
        cache_loc_update operator can return incorrect slots past column 15.
        """
        width = self.tokens.shape[1] + 1
        offsets = torch.arange(width, device=req_to_token.device)
        columns = prefix_lens.long().reshape(-1, 1) + offsets
        rows = req_pool_indices.long().reshape(-1, 1)
        return req_to_token[rows, columns].reshape(-1)

    def verify_rows(self, anchors, prefix_lens):
        """Physical rows are distinct even when siblings share a RoPE position."""
        roots = anchors.reshape(-1, 1)
        tokens = torch.cat((roots, self.tokens), dim=1)
        starts = prefix_lens.long().reshape(-1, 1)
        positions = torch.cat((starts, starts + self.depths), dim=1)
        return tokens, positions


def tree_append_rows(hidden, positions, cache_loc, swa_cache_loc, verify_width):
    """Align compacted hidden rows with each request's linear draft write slots.

    Commit lengths include the root and cannot exceed either the tree width
    or the draft block. Keep a static shape without a host read of lengths.
    """
    bs, block = positions.shape
    width = min(block, verify_width)
    hidden = hidden[: bs * verify_width].view(bs, verify_width, -1)[:, :width]

    def slots(loc):
        if loc is None:
            return None
        return loc.view(bs, block)[:, :width].reshape(-1)

    return (
        hidden.reshape(-1, hidden.shape[-1]),
        positions[:, :width].reshape(-1),
        slots(cache_loc),
        slots(swa_cache_loc),
    )


def accept_state_indices(path, steps):
    """Map logical accepted offsets (including optional -1 checkpoints) to nodes."""
    nodes = path.gather(1, steps.long().clamp_min(0).view(-1, 1)).flatten()
    return torch.where(steps >= 0, nodes, -1)
