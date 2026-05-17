import torch

from spectral_memory_geometry.spectral import covariance, eigensystem_desc, spectral_gap, subspace_overlap


def test_covariance_shape_and_symmetry():
    x = torch.randn(20, 5)
    c = covariance(x)
    assert c.shape == (5, 5)
    assert torch.allclose(c, c.T, atol=1e-6)


def test_spectral_gap_known_values():
    eigvals = torch.tensor([5.0, 3.0, 1.0, 0.5])
    assert torch.isclose(spectral_gap(eigvals, 2), torch.tensor(2.0))


def test_eigensystem_desc_sorted():
    c = torch.diag(torch.tensor([1.0, 4.0, 2.0]))
    spec = eigensystem_desc(c)
    assert torch.allclose(spec.eigvals, torch.tensor([4.0, 2.0, 1.0]))


def test_subspace_overlap_identity():
    u = torch.eye(4)[:, :2]
    v = torch.eye(4)[:, :2]
    assert torch.isclose(subspace_overlap(u, v), torch.tensor(1.0), atol=1e-6)
