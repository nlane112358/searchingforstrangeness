from __future__ import annotations

import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "runtime" / "inference"))

from inference_config import InferenceConfig, parse_arch, resolve_device
from preprocessing import prepare_sparse_plane, validate_feature_schema
from protocol import (
    DEFAULT_LIMITS,
    ProtocolError,
    ProtocolLimits,
    REQUEST_HEADER,
    REQUEST_MAGIC,
    REQUEST_VERSION,
    RESULT_HEADER,
    RESULT_MAGIC,
    RESULT_VERSION,
    decode_sparse_request,
    encode_results,
    read_sparse_request,
    write_results,
)


def _pack_request(
    *,
    magic: bytes = REQUEST_MAGIC,
    version: int = REQUEST_VERSION,
    nplanes: int = 3,
    height: int = 4,
    width: int = 4,
    feature_dim: int = 2,
    planes: list[tuple[list[int], list[float]]] | None = None,
) -> bytes:
    if planes is None:
        planes = [([], []) for _ in range(nplanes)]
    chunks = [REQUEST_HEADER.pack(magic, version, nplanes, height, width, feature_dim)]
    for coords, feats in planes:
        coord_arr = np.asarray(coords, dtype="<i4")
        feat_arr = np.asarray(feats, dtype="<f4")
        chunks.append(struct.pack("<Q", coord_arr.size // 2))
        chunks.append(coord_arr.tobytes())
        chunks.append(feat_arr.tobytes())
    return b"".join(chunks)


class InferenceConfigTests(unittest.TestCase):
    def test_defaults_and_empty_arch(self) -> None:
        self.assertEqual(parse_arch(""), InferenceConfig())

    def test_prefix_and_aliases(self) -> None:
        cfg = parse_arch(
            "binary:s=7,dev=cuda:0,thr=1.5,bb=small,embed=64,base=16,blocks=1|2|3,inch=3,ignored,foo=bar"
        )
        self.assertEqual(cfg.seed, 7)
        self.assertEqual(cfg.device, "cuda:0")
        self.assertEqual(cfg.threshold, 1.5)
        self.assertEqual(cfg.backbone, "small")
        self.assertEqual(cfg.embed_dim, 64)
        self.assertEqual(cfg.base, 16)
        self.assertEqual(cfg.blocks, (1, 2, 3))
        self.assertEqual(cfg.in_ch, 3)

    def test_device_without_prefix_preserves_cuda_index(self) -> None:
        cfg = parse_arch("device=cuda:1,channels=4")
        self.assertEqual(cfg.device, "cuda:1")
        self.assertEqual(cfg.in_ch, 4)

    def test_invalid_configs_raise_value_error(self) -> None:
        for bad in (
            "thr=nan",
            "in_ch=1",
            "in_ch=5",
            "embed_dim=0",
            "base=-1",
            "blocks=1|0",
            "device=",
        ):
            with self.subTest(arch=bad):
                with self.assertRaises(ValueError):
                    parse_arch(bad)

    def test_resolve_device(self) -> None:
        self.assertEqual(resolve_device("cpu", cuda_available=False), "cpu")
        self.assertEqual(resolve_device("cuda", cuda_available=True), "cuda")
        self.assertEqual(resolve_device("cuda", cuda_available=False), "cpu")
        self.assertEqual(resolve_device("cuda:0", cuda_available=True), "cuda:0")
        self.assertEqual(resolve_device("CUDA:2", cuda_available=False), "cpu")
        with self.assertRaises(ValueError):
            resolve_device("mps", cuda_available=True)


class PreprocessingTests(unittest.TestCase):
    def test_feature_schema_matrix(self) -> None:
        for payload_dim, model_ch in ((2, 2), (2, 3), (2, 4), (3, 3)):
            with self.subTest(payload_dim=payload_dim, model_ch=model_ch):
                validate_feature_schema(payload_dim, model_ch)
        for payload_dim, model_ch in ((3, 2), (3, 4), (1, 2), (2, 5)):
            with self.subTest(payload_dim=payload_dim, model_ch=model_ch):
                with self.assertRaises(RuntimeError):
                    validate_feature_schema(payload_dim, model_ch)

    def test_prepare_c2_thresholding_and_log1p(self) -> None:
        prepared = prepare_sparse_plane(
            np.array([0, 1, 2, 3], dtype=np.int32),
            np.array([0.5, 0.0, 3.0, 1.0], dtype=np.float32),
            payload_feature_dim=2,
            model_in_ch=2,
            height=4,
            width=4,
            threshold=1.0,
            batch_index=2,
        )
        self.assertEqual(prepared.available, 1.0)
        self.assertEqual(prepared.nnz, 1)
        self.assertTrue(np.array_equal(prepared.coordinates, np.array([[2, 2, 3]], dtype=np.int32)))
        expected = np.array([[1.0, math.log1p(3.0)]], dtype=np.float32)
        self.assertTrue(np.allclose(prepared.features, expected))

    def test_prepare_c3_and_c4_with_2ch_compat_and_3ch_dead_mask(self) -> None:
        p3 = prepare_sparse_plane(
            np.array([1, 2], dtype=np.int32),
            np.array([4.0, 1.0], dtype=np.float32),
            payload_feature_dim=2,
            model_in_ch=3,
            height=4,
            width=4,
            threshold=0.0,
        )
        self.assertTrue(np.allclose(p3.features, np.array([[math.log1p(4.0), 1.0, 0.0]], dtype=np.float32)))

        p4 = prepare_sparse_plane(
            np.array([1, 2], dtype=np.int32),
            np.array([4.0, 1.0, 1.0], dtype=np.float32),
            payload_feature_dim=3,
            model_in_ch=4,
            height=4,
            width=4,
            threshold=0.0,
        )
        self.assertTrue(
            np.allclose(p4.features, np.array([[1.0, math.log1p(4.0), 1.0, 1.0]], dtype=np.float32))
        )

    def test_empty_after_threshold_uses_dummy_site(self) -> None:
        prepared = prepare_sparse_plane(
            np.array([0, 0], dtype=np.int32),
            np.array([0.5, 1.0], dtype=np.float32),
            payload_feature_dim=2,
            model_in_ch=3,
            height=4,
            width=4,
            threshold=1.0,
            batch_index=1,
        )
        self.assertEqual(prepared.available, 0.0)
        self.assertEqual(prepared.nnz, 0)
        self.assertTrue(np.array_equal(prepared.coordinates, np.array([[1, 0, 0]], dtype=np.int32)))
        self.assertTrue(np.array_equal(prepared.features, np.zeros((1, 3), dtype=np.float32)))

    def test_invalid_inputs_raise_runtime_error(self) -> None:
        with self.assertRaises(RuntimeError):
            prepare_sparse_plane(
                np.array([0.5, 1.0]),
                np.array([1.0, 0.0]),
                payload_feature_dim=2,
                model_in_ch=2,
                height=4,
                width=4,
                threshold=0.0,
            )
        with self.assertRaises(RuntimeError):
            prepare_sparse_plane(
                np.array([4, 0]),
                np.array([1.0, 0.0]),
                payload_feature_dim=2,
                model_in_ch=2,
                height=4,
                width=4,
                threshold=0.0,
            )
        with self.assertRaises(RuntimeError):
            prepare_sparse_plane(
                np.array([0, 0]),
                np.array([float("nan"), 0.0]),
                payload_feature_dim=2,
                model_in_ch=2,
                height=4,
                width=4,
                threshold=0.0,
            )
        with self.assertRaises(RuntimeError):
            prepare_sparse_plane(
                np.array([0, 0]),
                np.array([1.0]),
                payload_feature_dim=2,
                model_in_ch=2,
                height=4,
                width=4,
                threshold=0.0,
            )


class ProtocolTests(unittest.TestCase):
    def test_decode_and_read_valid_request(self) -> None:
        payload = _pack_request(
            planes=[
                ([0, 1], [2.5, 1.0]),
                ([], []),
                ([2, 3], [4.5, 0.0]),
            ]
        )
        req = decode_sparse_request(payload, expected_planes=3, expected_height=4, expected_width=4)
        self.assertEqual((req.height, req.width, req.feature_dim), (4, 4, 2))
        self.assertEqual([plane.nnz for plane in req.planes], [1, 0, 1])
        self.assertTrue(np.array_equal(req.planes[0].coordinates, np.array([0, 1], dtype="<i4")))
        self.assertTrue(np.allclose(req.planes[2].features, np.array([4.5, 0.0], dtype="<f4")))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "req.iasp"
            path.write_bytes(payload)
            from_disk = read_sparse_request(path, expected_planes=3, expected_height=4, expected_width=4)
            self.assertEqual(from_disk.height, req.height)
            self.assertEqual(from_disk.planes[0].nnz, 1)

    def test_rejects_malformed_requests(self) -> None:
        cases = {
            "bad_magic": _pack_request(magic=b"NOPE"),
            "bad_version": _pack_request(version=9),
            "trailing": _pack_request() + b"\x00",
            "oob_row": _pack_request(planes=[([4, 0], [1.0, 0.0]), ([], []), ([], [])]),
            "nonfinite": _pack_request(planes=[([0, 0], [float("inf"), 0.0]), ([], []), ([], [])]),
            "too_many_nnz": _pack_request(
                height=1,
                width=1,
                planes=[([0, 0, 0, 0], [1.0, 0.0, 1.0, 0.0]), ([], []), ([], [])],
            ),
        }
        for label, payload in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(ProtocolError):
                    decode_sparse_request(payload, expected_planes=3)

        with self.assertRaises(ProtocolError):
            decode_sparse_request(_pack_request(), expected_height=8)

    def test_encode_and_write_results(self) -> None:
        encoded = encode_results([-0.25, 1.75])
        magic, version, count, reserved, payload_bytes = RESULT_HEADER.unpack(
            encoded[: RESULT_HEADER.size]
        )
        self.assertEqual((magic, version, count, reserved, payload_bytes), (RESULT_MAGIC, RESULT_VERSION, 2, 0, 8))
        values = np.frombuffer(encoded[RESULT_HEADER.size :], dtype="<f4")
        self.assertTrue(np.allclose(values, np.array([-0.25, 1.75], dtype="<f4")))

        self.assertEqual(len(encode_results([])), RESULT_HEADER.size)

        with self.assertRaises(ProtocolError):
            encode_results([float("nan")])
        with self.assertRaises(ProtocolError):
            encode_results([1.0, 2.0], limits=ProtocolLimits(max_result_values=1))
        self.assertGreater(DEFAULT_LIMITS.max_result_values, 0)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "res.iaok"
            write_results(out, [0.5])
            self.assertEqual(out.read_bytes(), encode_results([0.5]))


if __name__ == "__main__":
    unittest.main()
