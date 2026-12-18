"""Self-contained functional tests (synthetic tensors, CPU, no checkpoints).

Run from the repository root:  pytest -q
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sst import SST, ContinualEMR, ContinualTALL
from sst.clip import TaskVector


class _TV:
    def __init__(self, vector):
        self.vector = vector


def _task_vector(seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return _TV({
        # two tracked 2-D matrices (min dim >= 32), one an MLP layer
        "model.visual.transformer.resblocks.0.mlp.c_fc.weight": scale * torch.randn(96, 48, generator=g),
        "model.visual.transformer.resblocks.0.attn.out_proj.weight": scale * torch.randn(48, 48, generator=g),
        # not tracked: 4-D conv, 1-D bias, excluded text_projection
        "model.visual.conv1.weight": scale * torch.randn(48, 3, 4, 4, generator=g),
        "model.visual.ln_post.bias": scale * torch.randn(48, generator=g),
        "model.text_projection": scale * torch.randn(48, 48, generator=g),
    })


def _stream(merger, n=4, **add_kw):
    for i in range(n):
        merger.add_task(_task_vector(i), **add_kw)
    return merger


def test_sst_keys_and_shapes():
    m = _stream(SST(device="cpu"))
    ref = _task_vector(0).vector
    for idx in range(m.task_count):
        out = m.get_task_vector(idx)
        assert set(out) == set(ref)
        for k in ref:
            assert out[k].shape == ref[k].shape


def test_rank_schedule_frozen_at_second_arrival():
    m = SST(device="cpu")
    m.add_task(_task_vector(0))
    assert not m._rank_frozen            # schedule not yet fixed
    m.add_task(_task_vector(1))
    assert m._rank_frozen                # fixed at the second arrival
    diag = m.rank_diag_summary()
    assert diag["n_eligible"] == 2       # the two tracked 2-D matrices
    assert diag["r_final_min"] >= 8      # clipped to r_min


def test_storage_is_bounded_in_K():
    # per-task state matrices are r x r, far smaller than the ambient matrix
    m = _stream(SST(device="cpu"), n=4)
    key = "model.visual.transformer.resblocks.0.mlp.c_fc.weight"
    assert len(m._state_matrices[key]) == 4
    r = m._U_basis[key].shape[1]
    assert m._state_matrices[key][0].shape == (r, r)


def test_ablation_variants_run():
    for kw in (dict(align=False), dict(use_residual=False),
               dict(reconstruction="direct"), dict(reconstruction="base_only")):
        m = _stream(SST(device="cpu", **kw))
        out = m.get_task_vector(0)
        assert set(out) == set(_task_vector(0).vector)


def test_invalid_reconstruction_rejected():
    import pytest
    with pytest.raises(ValueError):
        SST(device="cpu", reconstruction="nonsense")


def test_baselines_run():
    ref = _task_vector(0).vector
    emr = _stream(ContinualEMR())
    assert set(emr.get_task_vector(0)) == set(ref)

    ptm = {k: torch.zeros_like(v) for k, v in ref.items()}
    tall = ContinualTALL(ptm, tall_mask_lambda=0.4)
    for i in range(4):
        tall.add_task(_task_vector(i))
    out = tall.get_task_vector(0)
    # C.TALL reconstructs only the tracked keys it accumulates
    assert set(out).issubset(set(ref))
    assert out


def test_taskvector_skips_integer_and_missing():
    ptm = {"a": torch.randn(4, 4), "i": torch.arange(4), "only_ptm": torch.randn(2)}
    ft = {"a": torch.randn(4, 4), "i": torch.arange(4) + 1, "only_ft": torch.randn(2)}
    tv = TaskVector(ptm, ft).vector
    assert set(tv) == {"a"}              # integer buffer and non-shared keys dropped
