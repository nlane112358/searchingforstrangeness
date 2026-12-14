#!/usr/bin/env python3
"""Cross-language IASP v2 / IAOK v1 round-trip test between C++17 and Python."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "runtime" / "inference"))

from protocol import read_sparse_request, write_results


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"Usage: {argv[0]} <path-to-test_standalone_cpp>", file=sys.stderr)
        return 2

    binary = argv[1]
    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        request_path = work_dir / "request.iasp"
        result_path = work_dir / "result.iaok"

        subprocess.run([binary, "--write-request", str(request_path)], check=True)

        req = read_sparse_request(
            request_path,
            expected_planes=3,
            expected_height=4,
            expected_width=4,
        )
        assert req.feature_dim == 2, req.feature_dim
        assert np.array_equal(req.planes[0].coordinates, np.array([0, 1], dtype="<i4"))
        assert np.array_equal(req.planes[1].coordinates, np.array([1, 2], dtype="<i4"))
        assert np.array_equal(req.planes[2].coordinates, np.array([2, 3], dtype="<i4"))
        assert np.allclose(req.planes[0].features, np.array([2.5, 1.0], dtype="<f4"))
        assert np.allclose(req.planes[1].features, np.array([3.5, 0.0], dtype="<f4"))
        assert np.allclose(req.planes[2].features, np.array([4.5, 1.0], dtype="<f4"))

        write_results(result_path, [-0.25, 1.75])
        subprocess.run([binary, "--read-result", str(result_path)], check=True)

    print("C++ / Python IASP v2 & IAOK v1 round-trip test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
