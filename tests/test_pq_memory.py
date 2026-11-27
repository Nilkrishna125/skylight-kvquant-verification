"""Fix B: chunked k-means distance equals Skylight's and is what k-means uses."""

import torch

import pq_memory


def test_chunked_distance_is_bit_identical_for_many_chunk_sizes():
    original = pq_memory.original_pairwise_distance()
    x = torch.randn(4, 257, 64) * 3
    c = torch.randn(4, 64, 64)
    expected = original(x, c)
    for chunk in (1, 64 * 64 * 4, 64 * 64 * 4 * 10, 1 << 30):
        actual = pq_memory.chunked_pairwise_distance(x, c, chunk_elements=chunk)
        assert actual.dtype == expected.dtype and torch.equal(actual, expected)


def test_install_routes_skylight_kmeans_through_the_chunked_distance(monkeypatch):
    pq_utils = pq_memory._pq_utils()
    original = pq_utils.pairwise_distance_batched
    calls = []
    real = pq_memory.chunked_pairwise_distance

    def counting(*args, **kwargs):
        calls.append(args[0].shape)
        return real(*args, **kwargs)

    try:
        pq_memory.install_chunked_kmeans()
        assert pq_utils.pairwise_distance_batched is pq_memory.chunked_pairwise_distance
        pq_memory.install_chunked_kmeans()  # idempotent
        monkeypatch.setattr(pq_utils, "pairwise_distance_batched", counting)
        pq_utils.kmeans_batched_pytorch(torch.randn(2, 50, 8), 4, 3)
        assert calls  # kmeans_batched looks the function up at call time
    finally:
        monkeypatch.undo()
        pq_memory.uninstall_chunked_kmeans()
    assert pq_utils.pairwise_distance_batched is original


def test_full_kmeans_check_passes_on_cpu():
    from verify_pq_kmeans import verify

    result = verify("cpu", n=1500)
    assert result["status"] == "passed" and result["case_count"] == 4
    assert pq_memory._pq_utils().pairwise_distance_batched is pq_memory.original_pairwise_distance()


def test_pq_backends_install_it_and_record_it():
    import inspect

    import backends
    import run_cwe

    assert "install_chunked_kmeans" in inspect.getsource(backends.build_adapter)
    assert "pq_kmeans_description" in inspect.getsource(run_cwe)
    assert pq_memory.description()["centroid_update"] == "Skylight's own (unchanged)"
