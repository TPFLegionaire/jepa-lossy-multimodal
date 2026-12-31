"""Open X-Embodiment (`gs://gresearch/robotics/...`) Dual-Backend Real-Sensor RLDS Streamer (`v0.4.0`).

Streams real-hardware contact-rich manipulation episodes directly from Google Cloud Storage following
the `dataset2path` convention of `google-deepmind/open_x_embodiment` (`Open_X_Embodiment_Datasets.ipynb`),
supporting two interchangeable execution backends:
  1. `"https_range"` (default when `tensorflow_datasets` is absent or for zero-bloat surgical shard streaming):
     Pure-Python concurrent HTTP `Range` TFRecord + `tf.train.Example` wire-format reader with full
     Castagnoli `CRC-32C` masked-checksum verification (`0` TensorFlow / protobuf dependencies, `0` GPU
     VRAM contention with PyTorch `DINOv2-S/14`).
  2. `"tfds"` (Google Colab `Open_X_Embodiment_Datasets.ipynb` compatibility path):
     Enforces `tf.config.set_visible_devices([], "GPU")` prior to calling
     `tfds.builder_from_directory(builder_dir=dataset2path(dataset_name))` so TensorFlow never pre-allocates
     CUDA memory needed by PyTorch `bfloat16 + TF32` token extraction and training.

Targets the two Open X-Embodiment sub-datasets containing synchronized real RGB cameras and calibrated
6-axis wrist force-torque (`F/T`) / wrench telemetry during contact-rich manipulation:
  - `stanford_kuka_multimodal_dataset_converted_externally_to_rlds` (Lee et al., ICRA 2019):
      Real 7-DoF Kuka IIWA peg-in-hole insertion with `(128, 128, 3)` RGB, `(128, 128, 1)` depth,
      and `ee_forces_continuous` of shape `(50, 6)` (50 high-rate 6-axis F/T substeps per vision step).
  - `iamlab_cmu_pickup_insert_converted_externally_to_rlds` (Saxena, Sharma & Kroemer, CoRL 2023):
      Real 7-DoF Franka Emika Panda object pickup and hole insertion with `(360, 640, 3)` workspace RGB,
      `(240, 320, 3)` physical wrist-mounted RGB camera (`wrist_image`), and `20D` robot state
      `[7x joint_angles, 1x gripper_open, 6x joint_torques, 6x ee_wrench]`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
import json
import struct
import time
from typing import Any, Literal
import urllib.error
import urllib.request
import warnings

import numpy as np
from PIL import Image

OXE_GCS_BUCKET_PREFIX = "gs://gresearch/robotics"
OXE_HTTPS_BUCKET_PREFIX = "https://storage.googleapis.com/gresearch/robotics"

STANFORD_KUKA_MULTIMODAL_DATASET = "stanford_kuka_multimodal_dataset_converted_externally_to_rlds"
IAMLAB_CMU_PICKUP_INSERT_DATASET = "iamlab_cmu_pickup_insert_converted_externally_to_rlds"

OXEStreamBackend = Literal["auto", "https_range", "tfds"]

# Precomputed Castagnoli CRC-32C (polynomial 0x1EDC6F41, reflected 0x82F63B78) lookup table
_CRC32C_POLY_REFLECTED = 0x82F63B78
_CRC32C_MASK_DELTA = 0xA282EAD8


def _build_crc32c_table() -> tuple[int, ...]:
    table: list[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = (crc >> 1) ^ _CRC32C_POLY_REFLECTED if (crc & 1) else (crc >> 1)
        table.append(crc & 0xFFFFFFFF)
    return tuple(table)


_CRC32C_TABLE: tuple[int, ...] = _build_crc32c_table()


def crc32c_bytes(data: bytes | memoryview) -> int:
    """Compute raw Castagnoli CRC-32C (`uint32`) over `data` (RFC 3720: `b'123456789' -> 0xE3069283`)."""
    crc = 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in memoryview(data):
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (crc ^ 0xFFFFFFFF) & 0xFFFFFFFF


def masked_crc32c(data: bytes | memoryview) -> int:
    """Compute TensorFlow TFRecord masked CRC-32C (`uint32`)."""
    crc = crc32c_bytes(data)
    rot = ((crc >> 15) | ((crc << 17) & 0xFFFFFFFF)) & 0xFFFFFFFF
    return (rot + _CRC32C_MASK_DELTA) & 0xFFFFFFFF


def verify_tfrecord_crc32c(data: bytes | memoryview, expected_masked_crc: int, *, label: str = "record") -> None:
    """Verify TFRecord masked CRC-32C checksum, raising `ValueError` on any bit corruption or truncation."""
    actual = masked_crc32c(data)
    exp = int(expected_masked_crc) & 0xFFFFFFFF
    if actual != exp:
        raise ValueError(f"TFRecord CRC32C mismatch on {label}: expected 0x{exp:08X}, computed 0x{actual:08X}.")


def dataset2path(dataset_name: str, *, bucket_prefix: str = OXE_GCS_BUCKET_PREFIX) -> str:
    """Resolve the canonical Open X-Embodiment RLDS GCS URI matching `Open_X_Embodiment_Datasets.ipynb`."""
    if not dataset_name or not dataset_name.strip():
        raise ValueError("dataset_name must be non-empty.")
    name = dataset_name.strip()
    if name == "robo_net":
        version = "1.0.0"
    elif name == "language_table":
        version = "0.0.1"
    else:
        version = "0.1.0"
    return f"{bucket_prefix.rstrip('/')}/{name}/{version}"


def dataset2https_url(dataset_name: str, filename: str, *, https_prefix: str = OXE_HTTPS_BUCKET_PREFIX) -> str:
    """Resolve public HTTPS object URL corresponding to `dataset2path(dataset_name)/{filename}`."""
    base = dataset2path(dataset_name, bucket_prefix=https_prefix)
    clean_fn = filename.lstrip("/")
    if not clean_fn:
        raise ValueError("filename must be non-empty.")
    return f"{base}/{clean_fn}"


@dataclass(frozen=True)
class StanfordKukaMultimodalEpisode:
    """Typed domain episode from `stanford_kuka_multimodal_dataset_converted_externally_to_rlds`."""

    episode_id: str
    language_instruction: str
    rgb_u8: np.ndarray  # [T, H, W, 3] uint8
    depth_m: np.ndarray  # [T, H, W] float32
    ee_forces_continuous: np.ndarray  # [T, 50, 6] float32 (50 inner F/T substeps per outer step)
    contact_substeps: np.ndarray  # [T, 50] float32
    joint_pos: np.ndarray  # [T, 7] float32
    joint_vel: np.ndarray  # [T, 7] float32
    ee_position: np.ndarray  # [T, 3] float32
    ee_orientation: np.ndarray  # [T, 4] float32
    ee_vel: np.ndarray  # [T, 3] float32
    action: np.ndarray  # [T, 4] float32

    @property
    def num_steps(self) -> int:
        return int(self.rgb_u8.shape[0])

    @property
    def proprio_wrench_bus_20d(self) -> np.ndarray:
        """Standardized `20D` `[cos(q_7), sin(q_7), mean_50_wrench_6]` proprio-wrench telemetry bus (`[T, 20]`)."""
        mean_wrench = self.ee_forces_continuous.mean(axis=1).astype(np.float32)
        return np.concatenate(
            [np.cos(self.joint_pos), np.sin(self.joint_pos), mean_wrench],
            axis=-1,
        ).astype(np.float32)

    @property
    def substep_force_norms_n(self) -> np.ndarray:
        """High-rate `(T, 50)` Euclidean 3D force norm `||F_{t, s}||_2` across all 50 substeps per vision step."""
        return np.linalg.norm(self.ee_forces_continuous[:, :, :3], axis=-1).astype(np.float32)

    @property
    def substep_peak_force_n(self) -> np.ndarray:
        """Outer-step worst-case inner force peak `max_{s in 0..49} ||F_{t, s}||_2` (`[T]`)."""
        return self.substep_force_norms_n.max(axis=1).astype(np.float32)

    @property
    def substep_mean_force_n(self) -> np.ndarray:
        """Outer-step time-averaged force norm `mean_{s in 0..49} ||F_{t, s}||_2` (`[T]`)."""
        return self.substep_force_norms_n.mean(axis=1).astype(np.float32)


@dataclass(frozen=True)
class IamlabFrankaPickupInsertEpisode:
    """Typed domain episode from `iamlab_cmu_pickup_insert_converted_externally_to_rlds`."""

    episode_id: str
    source_file_path: str
    language_instruction: str
    main_rgb_u8: np.ndarray  # [T, H, W, 3] uint8 (third-person workspace camera)
    wrist_rgb_u8: np.ndarray  # [T, H, W, 3] uint8 (physical wrist-mounted camera)
    joint_pos: np.ndarray  # [T, 7] float32
    gripper_open: np.ndarray  # [T] float32 (1.0 = open pre-grasp, 0.0 = closed grasping object)
    joint_torques: np.ndarray  # [T, 6] float32
    ee_wrench_6d: np.ndarray  # [T, 6] float32
    action: np.ndarray  # [T, 8] float32 ([3x eef_pos, 4x eef_quat, 1x gripper_cmd])

    @property
    def num_steps(self) -> int:
        return int(self.main_rgb_u8.shape[0])

    @property
    def eef_position(self) -> np.ndarray:
        """Cartesian end-effector position trajectory `[T, 3]` (`float32`, meters)."""
        return self.action[:, :3].astype(np.float32)

    @property
    def proprio_wrench_bus_20d(self) -> np.ndarray:
        """Standardized `20D` `[cos(q_7), sin(q_7), ee_wrench_6d]` proprio-wrench telemetry bus (`[T, 20]`)."""
        return np.concatenate(
            [np.cos(self.joint_pos), np.sin(self.joint_pos), self.ee_wrench_6d],
            axis=-1,
        ).astype(np.float32)


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    raise ValueError("Truncated protobuf varint in TFRecord payload.")


def _encode_varint(value: int) -> bytes:
    if value < 0:
        value += 1 << 64
    out = bytearray()
    while True:
        bits = value & 0x7F
        value >>= 7
        if value:
            out.append(bits | 0x80)
        else:
            out.append(bits)
            return bytes(out)


def parse_tf_example_proto(raw: bytes | memoryview) -> dict[str, list[bytes] | np.ndarray | list[int]]:
    """Decode `tf.train.Example` wire-format protobuf without requiring `tensorflow` or `protobuf`."""
    mv = memoryview(raw)
    pos = 0
    end = len(mv)
    out: dict[str, list[bytes] | np.ndarray | list[int]] = {}
    while pos < end:
        tag, pos = _read_varint(mv, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if field_num != 1 or wire_type != 2:
            raise ValueError(f"Invalid tf.train.Example top-level field {field_num} (wire {wire_type}).")
        flen, pos = _read_varint(mv, pos)
        fend = pos + flen
        if fend > end:
            raise ValueError("Truncated Features message in tf.train.Example.")
        while pos < fend:
            ftag, pos = _read_varint(mv, pos)
            if (ftag >> 3) != 1 or (ftag & 0x7) != 2:
                raise ValueError("Invalid FeatureEntry tag in tf.train.Example.")
            elen, pos = _read_varint(mv, pos)
            eend = pos + elen
            if eend > fend:
                raise ValueError("Truncated FeatureEntry in tf.train.Example.")
            key = ""
            val: list[bytes] | np.ndarray | list[int] = []
            while pos < eend:
                etag, pos = _read_varint(mv, pos)
                efn = etag >> 3
                ewt = etag & 0x7
                if efn == 1 and ewt == 2:
                    klen, pos = _read_varint(mv, pos)
                    key = bytes(mv[pos : pos + klen]).decode("utf-8")
                    pos += klen
                elif efn == 2 and ewt == 2:
                    vlen, pos = _read_varint(mv, pos)
                    vend = pos + vlen
                    while pos < vend:
                        vtag, pos = _read_varint(mv, pos)
                        vfn = vtag >> 3
                        vwt = vtag & 0x7
                        if vwt != 2:
                            raise ValueError(f"Invalid Feature list wire type {vwt}.")
                        l_len, pos = _read_varint(mv, pos)
                        lend = pos + l_len
                        if vfn == 1:
                            blist: list[bytes] = []
                            while pos < lend:
                                btag, pos = _read_varint(mv, pos)
                                if (btag >> 3) != 1 or (btag & 0x7) != 2:
                                    raise ValueError("Invalid BytesList value tag.")
                                blen, pos = _read_varint(mv, pos)
                                blist.append(bytes(mv[pos : pos + blen]))
                                pos += blen
                            val = blist
                        elif vfn == 2:
                            flist: list[np.ndarray] = []
                            while pos < lend:
                                ft2, pos = _read_varint(mv, pos)
                                if (ft2 >> 3) == 1 and (ft2 & 0x7) == 2:
                                    plen, pos = _read_varint(mv, pos)
                                    flist.append(np.frombuffer(mv[pos : pos + plen], dtype="<f4").copy())
                                    pos += plen
                                elif (ft2 >> 3) == 1 and (ft2 & 0x7) == 5:
                                    flist.append(np.frombuffer(mv[pos : pos + 4], dtype="<f4").copy())
                                    pos += 4
                                else:
                                    raise ValueError("Invalid FloatList value tag.")
                            val = np.concatenate(flist) if flist else np.zeros((0,), dtype=np.float32)
                        elif vfn == 3:
                            ilist: list[int] = []
                            while pos < lend:
                                it2, pos = _read_varint(mv, pos)
                                if (it2 >> 3) == 1 and (it2 & 0x7) == 2:
                                    plen, pos = _read_varint(mv, pos)
                                    sub_pos = pos
                                    while sub_pos < pos + plen:
                                        iv, sub_pos = _read_varint(mv, sub_pos)
                                        if iv >= (1 << 63):
                                            iv -= 1 << 64
                                        ilist.append(iv)
                                    pos += plen
                                elif (it2 >> 3) == 1 and (it2 & 0x7) == 0:
                                    iv, pos = _read_varint(mv, pos)
                                    if iv >= (1 << 63):
                                        iv -= 1 << 64
                                    ilist.append(iv)
                                else:
                                    raise ValueError("Invalid Int64List value tag.")
                            val = ilist
                        else:
                            pos = lend
                else:
                    raise ValueError(f"Invalid FeatureEntry field {efn}.")
            out[key] = val
    return out


def pack_tfrecord_example(features: dict[str, list[bytes] | np.ndarray | list[int]]) -> bytes:
    """Serialize `features` into a CRC32C-authenticated TFRecord (`tf.train.Example`) record."""
    entries = bytearray()
    for key, val in features.items():
        kb = key.encode("utf-8")
        entry = bytearray(b"\x0a" + _encode_varint(len(kb)) + kb)
        if isinstance(val, np.ndarray):
            arr = np.asarray(val, dtype="<f4").reshape(-1).tobytes()
            flist = b"\x0a" + _encode_varint(len(arr)) + arr
            feat = b"\x12" + _encode_varint(len(flist)) + flist
        elif isinstance(val, list) and (not val or isinstance(val[0], bytes)):
            b_inner = bytearray()
            for item in val:
                assert isinstance(item, bytes)
                b_inner.extend(b"\x0a" + _encode_varint(len(item)) + item)
            feat = b"\x0a" + _encode_varint(len(b_inner)) + bytes(b_inner)
        else:
            i_inner = bytearray()
            for iv in val:
                i_inner.extend(_encode_varint(int(iv)))
            ilist = b"\x0a" + _encode_varint(len(i_inner)) + bytes(i_inner)
            feat = b"\x1a" + _encode_varint(len(ilist)) + ilist
        entry.extend(b"\x12" + _encode_varint(len(feat)) + feat)
        entries.extend(b"\x0a" + _encode_varint(len(entry)) + bytes(entry))

    payload = b"\x0a" + _encode_varint(len(entries)) + bytes(entries)
    len_bytes = struct.pack("<Q", len(payload))
    len_crc = struct.pack("<I", masked_crc32c(len_bytes))
    pay_crc = struct.pack("<I", masked_crc32c(payload))
    return len_bytes + len_crc + payload + pay_crc


def iter_tfrecord_buffer(buf: bytes | memoryview) -> list[dict[str, list[bytes] | np.ndarray | list[int]]]:
    """Parse and CRC32C-verify all TFRecord `tf.train.Example` records from an in-memory buffer."""
    mv = memoryview(buf)
    pos = 0
    end = len(mv)
    records: list[dict[str, list[bytes] | np.ndarray | list[int]]] = []
    idx = 0
    while pos < end:
        if pos + 16 > end:
            raise ValueError(f"Truncated TFRecord header at record {idx}.")
        len_bytes = mv[pos : pos + 8]
        rec_len = struct.unpack("<Q", len_bytes)[0]
        len_crc = struct.unpack("<I", mv[pos + 8 : pos + 12])[0]
        verify_tfrecord_crc32c(len_bytes, len_crc, label=f"record[{idx}].length")
        p_start = pos + 12
        p_end = p_start + rec_len
        if p_end + 4 > end:
            raise ValueError(f"Truncated TFRecord payload at record {idx}: needed {rec_len} bytes.")
        payload = mv[p_start:p_end]
        pay_crc = struct.unpack("<I", mv[p_end : p_end + 4])[0]
        verify_tfrecord_crc32c(payload, pay_crc, label=f"record[{idx}].payload")
        records.append(parse_tf_example_proto(payload))
        pos = p_end + 4
        idx += 1
    return records


def _http_get_bytes(url: str, *, byte_range: tuple[int, int] | None = None, retries: int = 3, timeout: float = 45.0) -> bytes:
    headers: dict[str, str] = {}
    if byte_range is not None:
        start, end = int(byte_range[0]), int(byte_range[1])
        if start < 0 or end < start:
            raise ValueError(f"Invalid HTTP byte_range={byte_range}.")
        headers["Range"] = f"bytes={start}-{end}"
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                data = resp.read()
                if byte_range is not None and status == 200:
                    # Fallback for HTTP mirrors/proxies that ignore Range and return 200 OK full body
                    start, end = int(byte_range[0]), int(byte_range[1])
                    return data[start : end + 1]
                return data
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            last_err = err
            if attempt + 1 < retries:
                time.sleep(0.6 * (2**attempt))
    raise RuntimeError(f"Failed to stream {url} (range={byte_range}) after {retries} attempts: {last_err}") from last_err


def fetch_oxe_dataset_info(dataset_name: str, *, https_prefix: str = OXE_HTTPS_BUCKET_PREFIX) -> dict[str, Any]:
    """Fetch and parse `dataset_info.json` from `https://storage.googleapis.com/gresearch/robotics/...`."""
    url = dataset2https_url(dataset_name, "dataset_info.json", https_prefix=https_prefix)
    raw = _http_get_bytes(url, timeout=20.0)
    return json.loads(raw.decode("utf-8"))


def _stream_records_from_https_shard(
    shard_url: str,
    max_records: int,
) -> list[dict[str, list[bytes] | np.ndarray | list[int]]]:
    """Stream up to `max_records` CRC32C-verified TFRecord examples from `shard_url` via HTTP `Range`."""
    records: list[dict[str, list[bytes] | np.ndarray | list[int]]] = []
    offset = 0
    for idx in range(max_records):
        try:
            head = _http_get_bytes(shard_url, byte_range=(offset, offset + 11), timeout=20.0)
        except RuntimeError as err:
            if "416" in str(err) and idx > 0:
                break
            raise
        if len(head) < 12:
            break
        len_bytes = head[:8]
        rec_len = struct.unpack("<Q", len_bytes)[0]
        len_crc = struct.unpack("<I", head[8:12])[0]
        verify_tfrecord_crc32c(len_bytes, len_crc, label=f"{shard_url}#rec{idx}.length")

        body_and_crc = _http_get_bytes(shard_url, byte_range=(offset + 12, offset + 12 + rec_len + 3), timeout=75.0)
        if len(body_and_crc) != rec_len + 4:
            raise ValueError(f"Short HTTP Range read on {shard_url}: expected {rec_len + 4}, got {len(body_and_crc)}.")
        payload = memoryview(body_and_crc)[:rec_len]
        pay_crc = struct.unpack("<I", body_and_crc[rec_len : rec_len + 4])[0]
        verify_tfrecord_crc32c(payload, pay_crc, label=f"{shard_url}#rec{idx}.payload")
        records.append(parse_tf_example_proto(payload))
        offset += 12 + rec_len + 4
    return records


def _decode_png_sequence(png_list: list[bytes], image_size: tuple[int, int] | None) -> np.ndarray:
    frames: list[np.ndarray] = []
    for raw_png in png_list:
        im = Image.open(io.BytesIO(raw_png)).convert("RGB")
        if image_size is not None and im.size != (image_size[1], image_size[0]):
            im = im.resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR)
        frames.append(np.asarray(im, dtype=np.uint8))
    return np.stack(frames, axis=0)


def decode_stanford_kuka_example(
    ex: dict[str, Any],
    episode_id: str,
    *,
    image_size: tuple[int, int] | None = (84, 84),
) -> StanfordKukaMultimodalEpisode:
    """Parse an untyped `tf.train.Example` feature map into a validated `StanfordKukaMultimodalEpisode`."""
    img_bytes = ex["steps/observation/image"]
    if not isinstance(img_bytes, list) or len(img_bytes) == 0:
        raise ValueError(f"Episode {episode_id} has empty steps/observation/image.")
    t = len(img_bytes)
    rgb_u8 = _decode_png_sequence(img_bytes, image_size=image_size)

    raw_depth = np.asarray(ex["steps/observation/depth_image"], dtype=np.float32).reshape(t, 128, 128)
    if image_size is not None and image_size != (128, 128):
        d_resized = [
            np.asarray(
                Image.fromarray(raw_depth[k], mode="F").resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            for k in range(t)
        ]
        depth_m = np.stack(d_resized, axis=0)
    else:
        depth_m = raw_depth

    lang_raw = ex.get("steps/language_instruction", [b"insert the peg into the hole"])
    lang = (
        lang_raw[0].decode("utf-8", errors="replace")
        if isinstance(lang_raw, list) and lang_raw and isinstance(lang_raw[0], bytes)
        else "insert the peg into the hole"
    )

    return StanfordKukaMultimodalEpisode(
        episode_id=episode_id,
        language_instruction=lang,
        rgb_u8=rgb_u8,
        depth_m=depth_m,
        ee_forces_continuous=np.asarray(ex["steps/observation/ee_forces_continuous"], dtype=np.float32).reshape(t, 50, 6),
        contact_substeps=np.asarray(ex["steps/observation/contact"], dtype=np.float32).reshape(t, 50),
        joint_pos=np.asarray(ex["steps/observation/joint_pos"], dtype=np.float32).reshape(t, 7),
        joint_vel=np.asarray(ex["steps/observation/joint_vel"], dtype=np.float32).reshape(t, 7),
        ee_position=np.asarray(ex["steps/observation/ee_position"], dtype=np.float32).reshape(t, 3),
        ee_orientation=np.asarray(ex["steps/observation/ee_orientation"], dtype=np.float32).reshape(t, 4),
        ee_vel=np.asarray(ex["steps/observation/ee_vel"], dtype=np.float32).reshape(t, 3),
        action=np.asarray(ex["steps/action"], dtype=np.float32).reshape(t, 4),
    )


def decode_iamlab_pickup_insert_example(
    ex: dict[str, Any],
    episode_id: str,
    *,
    image_size: tuple[int, int] | None = (84, 84),
) -> IamlabFrankaPickupInsertEpisode:
    """Parse an untyped `tf.train.Example` feature map into a validated `IamlabFrankaPickupInsertEpisode`."""
    main_bytes = ex["steps/observation/image"]
    wrist_bytes = ex["steps/observation/wrist_image"]
    if not isinstance(main_bytes, list) or not isinstance(wrist_bytes, list) or len(main_bytes) == 0:
        raise ValueError(f"Episode {episode_id} missing main/wrist RGB sequence.")
    t = len(main_bytes)
    if len(wrist_bytes) != t:
        raise ValueError(f"Episode {episode_id} main/wrist length mismatch: {t} vs {len(wrist_bytes)}.")

    main_rgb = _decode_png_sequence(main_bytes, image_size=image_size)
    wrist_rgb = _decode_png_sequence(wrist_bytes, image_size=image_size)
    state = np.asarray(ex["steps/observation/state"], dtype=np.float32).reshape(t, 20)
    action = np.asarray(ex["steps/action"], dtype=np.float32).reshape(t, 8)

    lang_raw = ex.get("steps/language_instruction", [b""])
    lang = (
        lang_raw[0].decode("utf-8", errors="replace")
        if isinstance(lang_raw, list) and lang_raw and isinstance(lang_raw[0], bytes)
        else ""
    )
    fp_raw = ex.get("episode_metadata/file_path", [b""])
    fp = (
        fp_raw[0].decode("utf-8", errors="replace")
        if isinstance(fp_raw, list) and fp_raw and isinstance(fp_raw[0], bytes)
        else ""
    )

    return IamlabFrankaPickupInsertEpisode(
        episode_id=episode_id,
        source_file_path=fp,
        language_instruction=lang,
        main_rgb_u8=main_rgb,
        wrist_rgb_u8=wrist_rgb,
        joint_pos=state[:, 0:7].copy(),
        gripper_open=state[:, 7].copy(),
        joint_torques=state[:, 8:14].copy(),
        ee_wrench_6d=state[:, 14:20].copy(),
        action=action,
    )


def _configure_tf_cpu_only_and_load_tfds(
    dataset_name: str,
    *,
    gcs_prefix: str = OXE_GCS_BUCKET_PREFIX,
    tf_module: Any | None = None,
    tfds_module: Any | None = None,
) -> Any:
    """Follow `Open_X_Embodiment_Datasets.ipynb` (`tfds.builder_from_directory`) while preventing TF GPU VRAM grab."""
    tf = tf_module
    tfds = tfds_module
    if tf is None:
        import tensorflow as tf  # type: ignore[import-not-found]
    if tfds is None:
        import tensorflow_datasets as tfds  # type: ignore[import-not-found]

    # Critical Colab RTX 6000 guard: hide GPUs from TensorFlow before dataset creation so PyTorch keeps 100% VRAM
    if hasattr(tf, "config") and hasattr(tf.config, "set_visible_devices"):
        try:
            tf.config.set_visible_devices([], "GPU")
        except RuntimeError as exc:
            warnings.warn(
                f"TensorFlow runtime was already initialized before oxe_stream tfds load ({exc}); "
                "use backend='https_range' or disable TF GPU visibility before first TF op.",
                RuntimeWarning,
                stacklevel=2,
            )

    uri = dataset2path(dataset_name, bucket_prefix=gcs_prefix)
    builder = tfds.builder_from_directory(builder_dir=uri)
    split = next(iter(builder.info.splits.keys()))
    return builder.as_dataset(split=split)


def _resize_np_rgb_batch(arr_thwc: np.ndarray, image_size: tuple[int, int] | None) -> np.ndarray:
    if image_size is None or (arr_thwc.shape[1], arr_thwc.shape[2]) == image_size:
        return np.asarray(arr_thwc, dtype=np.uint8)
    return np.stack(
        [
            np.asarray(
                Image.fromarray(arr_thwc[k]).convert("RGB").resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            for k in range(arr_thwc.shape[0])
        ],
        axis=0,
    )


def stream_stanford_kuka_multimodal_episodes(
    num_episodes: int = 32,
    *,
    backend: OXEStreamBackend = "auto",
    image_size: tuple[int, int] | None = (84, 84),
    shard_indices: tuple[int, ...] | None = None,
    max_workers: int = 4,
    https_prefix: str = OXE_HTTPS_BUCKET_PREFIX,
    gcs_prefix: str = OXE_GCS_BUCKET_PREFIX,
    tf_module: Any | None = None,
    tfds_module: Any | None = None,
) -> list[StanfordKukaMultimodalEpisode]:
    """Stream `num_episodes` real Kuka IIWA `(50, 6)` F/T peg-insertion episodes from `gs://gresearch/robotics`."""
    if num_episodes <= 0:
        return []

    use_backend = "https_range" if backend == "auto" else backend
    if use_backend == "tfds":
        ds = _configure_tf_cpu_only_and_load_tfds(
            STANFORD_KUKA_MULTIMODAL_DATASET,
            gcs_prefix=gcs_prefix,
            tf_module=tf_module,
            tfds_module=tfds_module,
        )
        out_tfds: list[StanfordKukaMultimodalEpisode] = []
        for idx, ep in enumerate(ds.take(num_episodes)):
            steps = list(ep["steps"])
            rgb = _resize_np_rgb_batch(np.stack([np.asarray(s["observation"]["image"]) for s in steps]), image_size)
            raw_d = np.stack([np.asarray(s["observation"]["depth_image"]).squeeze(-1) for s in steps]).astype(np.float32)
            if image_size is not None and (raw_d.shape[1], raw_d.shape[2]) != image_size:
                depth = np.stack(
                    [
                        np.asarray(
                            Image.fromarray(raw_d[k], mode="F").resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR),
                            dtype=np.float32,
                        )
                        for k in range(raw_d.shape[0])
                    ]
                )
            else:
                depth = raw_d
            lang_b = np.asarray(steps[0]["language_instruction"]).item()
            lang_s = lang_b.decode("utf-8", errors="replace") if isinstance(lang_b, bytes) else str(lang_b)
            out_tfds.append(
                StanfordKukaMultimodalEpisode(
                    episode_id=f"tfds_ep_{idx:04d}",
                    language_instruction=lang_s,
                    rgb_u8=rgb,
                    depth_m=depth,
                    ee_forces_continuous=np.stack([np.asarray(s["observation"]["ee_forces_continuous"], dtype=np.float32) for s in steps]),
                    contact_substeps=np.stack([np.asarray(s["observation"]["contact"], dtype=np.float32) for s in steps]),
                    joint_pos=np.stack([np.asarray(s["observation"]["joint_pos"], dtype=np.float32) for s in steps]),
                    joint_vel=np.stack([np.asarray(s["observation"]["joint_vel"], dtype=np.float32) for s in steps]),
                    ee_position=np.stack([np.asarray(s["observation"]["ee_position"], dtype=np.float32) for s in steps]),
                    ee_orientation=np.stack([np.asarray(s["observation"]["ee_orientation"], dtype=np.float32) for s in steps]),
                    ee_vel=np.stack([np.asarray(s["observation"]["ee_vel"], dtype=np.float32) for s in steps]),
                    action=np.stack([np.asarray(s["action"], dtype=np.float32) for s in steps]),
                )
            )
        return out_tfds

    info = fetch_oxe_dataset_info(STANFORD_KUKA_MULTIMODAL_DATASET, https_prefix=https_prefix)
    total_shards = len(info["splits"][0]["shardLengths"])
    if shard_indices is None:
        n_shards_use = min(total_shards, max(1, min(8, num_episodes)))
        step_s = max(1, total_shards // n_shards_use)
        shards = tuple((i * step_s) % total_shards for i in range(n_shards_use))
    else:
        shards = shard_indices

    per_shard = max(1, (num_episodes + len(shards) - 1) // len(shards))

    def _fetch_one_shard(s_idx: int) -> list[StanfordKukaMultimodalEpisode]:
        fn = f"{STANFORD_KUKA_MULTIMODAL_DATASET}-train.tfrecord-{s_idx:05d}-of-{total_shards:05d}"
        url = dataset2https_url(STANFORD_KUKA_MULTIMODAL_DATASET, fn, https_prefix=https_prefix)
        raw_recs = _stream_records_from_https_shard(url, max_records=per_shard)
        return [
            decode_stanford_kuka_example(rec, f"kuka_s{s_idx:05d}_e{r_i:02d}", image_size=image_size)
            for r_i, rec in enumerate(raw_recs)
        ]

    episodes: list[StanfordKukaMultimodalEpisode] = []
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(shards)))) as pool:
        for batch_eps in pool.map(_fetch_one_shard, shards):
            episodes.extend(batch_eps)
    return episodes[:num_episodes]


def stream_iamlab_pickup_insert_episodes(
    num_episodes: int = 24,
    *,
    backend: OXEStreamBackend = "auto",
    image_size: tuple[int, int] | None = (84, 84),
    shard_indices: tuple[int, ...] | None = None,
    max_workers: int = 4,
    https_prefix: str = OXE_HTTPS_BUCKET_PREFIX,
    gcs_prefix: str = OXE_GCS_BUCKET_PREFIX,
    tf_module: Any | None = None,
    tfds_module: Any | None = None,
) -> list[IamlabFrankaPickupInsertEpisode]:
    """Stream `num_episodes` real Franka Panda `6D` wrench + wrist-camera episodes from `gs://gresearch/robotics`."""
    if num_episodes <= 0:
        return []

    use_backend = "https_range" if backend == "auto" else backend
    if use_backend == "tfds":
        ds = _configure_tf_cpu_only_and_load_tfds(
            IAMLAB_CMU_PICKUP_INSERT_DATASET,
            gcs_prefix=gcs_prefix,
            tf_module=tf_module,
            tfds_module=tfds_module,
        )
        out_tfds: list[IamlabFrankaPickupInsertEpisode] = []
        for idx, ep in enumerate(ds.take(num_episodes)):
            steps = list(ep["steps"])
            m_rgb = _resize_np_rgb_batch(np.stack([np.asarray(s["observation"]["image"]) for s in steps]), image_size)
            w_rgb = _resize_np_rgb_batch(np.stack([np.asarray(s["observation"]["wrist_image"]) for s in steps]), image_size)
            st = np.stack([np.asarray(s["observation"]["state"], dtype=np.float32) for s in steps])
            ac = np.stack([np.asarray(s["action"], dtype=np.float32) for s in steps])
            lang_b = np.asarray(steps[0]["language_instruction"]).item()
            lang_s = lang_b.decode("utf-8", errors="replace") if isinstance(lang_b, bytes) else str(lang_b)
            fp_b = np.asarray(ep.get("episode_metadata", {}).get("file_path", b"")).item() if "episode_metadata" in ep else b""
            fp_s = fp_b.decode("utf-8", errors="replace") if isinstance(fp_b, bytes) else str(fp_b)
            out_tfds.append(
                IamlabFrankaPickupInsertEpisode(
                    episode_id=f"tfds_ep_{idx:04d}",
                    source_file_path=fp_s,
                    language_instruction=lang_s,
                    main_rgb_u8=m_rgb,
                    wrist_rgb_u8=w_rgb,
                    joint_pos=st[:, 0:7].copy(),
                    gripper_open=st[:, 7].copy(),
                    joint_torques=st[:, 8:14].copy(),
                    ee_wrench_6d=st[:, 14:20].copy(),
                    action=ac,
                )
            )
        return out_tfds

    info = fetch_oxe_dataset_info(IAMLAB_CMU_PICKUP_INSERT_DATASET, https_prefix=https_prefix)
    total_shards = len(info["splits"][0]["shardLengths"])
    if shard_indices is None:
        step_s = max(1, total_shards // num_episodes)
        shards = tuple((i * step_s) % total_shards for i in range(num_episodes))
    else:
        shards = shard_indices

    per_shard = max(1, (num_episodes + len(shards) - 1) // len(shards))

    def _fetch_one_shard(s_idx: int) -> list[IamlabFrankaPickupInsertEpisode]:
        fn = f"{IAMLAB_CMU_PICKUP_INSERT_DATASET}-train.tfrecord-{s_idx:05d}-of-{total_shards:05d}"
        url = dataset2https_url(IAMLAB_CMU_PICKUP_INSERT_DATASET, fn, https_prefix=https_prefix)
        raw_recs = _stream_records_from_https_shard(url, max_records=per_shard)
        return [
            decode_iamlab_pickup_insert_example(rec, f"iamlab_s{s_idx:05d}_e{r_i:02d}", image_size=image_size)
            for r_i, rec in enumerate(raw_recs)
        ]

    episodes: list[IamlabFrankaPickupInsertEpisode] = []
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(shards)))) as pool:
        for batch_eps in pool.map(_fetch_one_shard, shards):
            episodes.extend(batch_eps)
    return episodes[:num_episodes]


def build_kuka_real_depth_foreground_occlusion(
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
) -> np.ndarray:
    """Construct real-pixel foreground wrist/arm occlusion frames `[T, H, W, 3]` (`uint8`) from real Kuka camera
    observations using the episode's lowest-depth (`depth_m`) robot-arm foreground silhouette (`gate_a == 1.0`)."""
    t, h, w, _ = rgb_u8.shape
    out = rgb_u8.copy()
    # Select the frame in the episode where the real Kuka wrist/peg approaches closest in the depth buffer
    valid_d = np.where(depth_m > 0.02, depth_m, 99.0)
    near_scores = np.percentile(valid_d, 18, axis=(1, 2))
    src_idx = int(np.argmin(near_scores))
    src_rgb = rgb_u8[src_idx]
    src_d = valid_d[src_idx]
    thresh = float(np.percentile(src_d, 34))
    fg_mask = src_d <= thresh  # [H, W] real physical foreground arm/wrist silhouette

    # Sweep the real robot-arm foreground across the peg-hole center during contact frames
    for k in range(t):
        dx = int(round(5.0 * np.sin(0.35 * k)))
        dy = int(round(4.0 * np.cos(0.28 * k)))
        shifted_rgb = np.roll(np.roll(src_rgb, dy, axis=0), dx, axis=1)
        shifted_m = np.roll(np.roll(fg_mask, dy, axis=0), dx, axis=1)
        # Ensure central peg-hole region experiences real-arm foreground self-occlusion
        cy0, cy1 = h // 4, (3 * h) // 4
        cx0, cx1 = w // 4, (3 * w) // 4
        core_patch = np.roll(src_rgb, dx, axis=1)[cy0:cy1, cx0:cx1]
        frame = np.where(shifted_m[:, :, None], shifted_rgb, out[k])
        frame[cy0:cy1, cx0:cx1] = core_patch
        out[k] = frame
    return out
