import torch

from spectral_memory_geometry.adapters import SpectralMemoryAdapter, damp_subspace


def test_adapter_shape():
    adapter = SpectralMemoryAdapter(hidden_dim=16, rank=4)
    h = torch.randn(8, 16)
    out = adapter(h)
    assert out.shape == h.shape


def test_damp_subspace_removes_basis_component():
    h = torch.tensor([[1.0, 2.0, 3.0]])
    basis = torch.eye(3)[:, :1]
    out = damp_subspace(h, basis, alpha=1.0)
    assert torch.allclose(out[:, 0], torch.zeros(1))
    assert torch.allclose(out[:, 1:], h[:, 1:])
