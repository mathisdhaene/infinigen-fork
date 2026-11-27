import argparse
import copy
import json
import math
import random
import time
from collections import Counter, defaultdict
from itertools import combinations, permutations
from pathlib import Path
from statistics import median

import numpy as np
from infinigen_examples import bedlam360_proxy_geometry as proxy_geometry
from shapely.geometry import Point, Polygon

from infinigen_examples.validate_scene_collision_metadata import (
    CAPSULE_HEIGHT_M,
    CAPSULE_RADIUS_M,
    DEFAULT_BEDLAM_NPZ_ROOT,
    DEFAULT_NPZ_TRANS_GROUND_AXES,
    ROOT_EXPORT_SCHEMA_VERSION,
    _collect_motion_root_paths,
    _evaluate_motion_root_pair,
    _extract_trans_ground_components,
    _find_room,
    _find_room_obstacles,
    _load_metadata,
    _load_motion_root_json,
    _motion_id_from_payload,
    _obstacle_polygon,
    _room_polygon,
    _transform_motion_root_to_spawn,
    _yaw_from_axis_angle,
    _write_json,
    export_motion_root_from_npz,
)

MOTION_SET_MODE = "starterpack_only"
STARTERPACK_WHITELIST_PATH = Path(
    "/media/mathis/PANO/bedlam2_render/config/whitelist_animations_starterpack.json"
)
TRAINING_WHITELIST_PATH = Path(
    "/media/mathis/PANO/bedlam2_render/config/whitelist_animations_training.json"
)
MIN_HUMAN_WALL_CLEARANCE_M = 0.8
MIN_HUMAN_OBSTACLE_CLEARANCE_M = 0.25
HUMAN_BOUNDS_XY_HALF_EXTENT_M = 0.45
HUMAN_BOUNDS_Z_MIN_M = -0.05
HUMAN_BOUNDS_Z_MAX_M = 1.95

PATH_LENGTH_BINS_M = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, float("inf"))
DEFAULT_CAMERA_DISTANCE_BINS_M = (0.0, 1.5, 3.0, 999.0)
DEFAULT_AZIMUTH_BIN_COUNT = 8
DEFAULT_AZIMUTH_BIN_COUNT_FINE = 12
DEFAULT_SCALE_BIN_THRESHOLDS_M = (0.75, 1.5, 3.0, 5.0)
DEFAULT_SMPLX_MODEL_DIR = Path("/media/mathis/PANO/BEDLAM2/models")
SMPLX_COLLISION_JOINTS = {
    "pelvis": 0,
    "left_hip": 1,
    "right_hip": 2,
    "spine1": 3,
    "left_knee": 4,
    "right_knee": 5,
    "spine2": 6,
    "left_ankle": 7,
    "right_ankle": 8,
    "spine3": 9,
    "left_foot": 10,
    "right_foot": 11,
    "neck": 12,
    "left_collar": 13,
    "right_collar": 14,
    "head": 15,
    "left_shoulder": 16,
    "right_shoulder": 17,
    "left_elbow": 18,
    "right_elbow": 19,
    "left_wrist": 20,
    "right_wrist": 21,
}
SMPLX_COLLISION_SEGMENTS = (
    ("torso_pelvis_spine", "pelvis", "spine3", 0.18),
    ("torso_spine_head", "spine3", "head", 0.16),
    ("left_upper_arm", "left_shoulder", "left_elbow", 0.08),
    ("left_lower_arm", "left_elbow", "left_wrist", 0.07),
    ("right_upper_arm", "right_shoulder", "right_elbow", 0.08),
    ("right_lower_arm", "right_elbow", "right_wrist", 0.07),
    ("left_thigh", "left_hip", "left_knee", 0.12),
    ("left_shin", "left_knee", "left_ankle", 0.10),
    ("left_foot", "left_ankle", "left_foot", 0.08),
    ("right_thigh", "right_hip", "right_knee", 0.12),
    ("right_shin", "right_knee", "right_ankle", 0.10),
    ("right_foot", "right_ankle", "right_foot", 0.08),
)


def _expected_vertical_axis_for_ground_axes(npz_trans_ground_axes):
    return "y" if str(npz_trans_ground_axes) == "xz" else "z"


def _root_cache_validation(
    motion_id,
    cache_path,
    npz_path,
    requested_axes,
):
    if not Path(cache_path).exists():
        return False, "missing_cache", {}
    try:
        payload = _load_motion_root_json(cache_path)
    except Exception as exc:
        return False, f"unreadable_cache:{exc}", {}
    source = payload.get("source") or {}
    cached_schema = payload.get("root_export_schema_version")
    cached_axes = payload.get("trans_ground_axes")
    cached_vertical_axis = payload.get("vertical_axis")
    cached_motion_id = _normalize_motion_id(
        source.get("asset_id") or _motion_id_from_payload(payload, fallback_path=cache_path)
    )
    cached_npz_path = str(source.get("npz_path") or "")
    requested_npz_path = str(npz_path)
    metadata = {
        "cached_schema_version": cached_schema,
        "cached_trans_ground_axes": cached_axes,
        "cached_vertical_axis": cached_vertical_axis,
        "cached_motion_id": cached_motion_id,
        "cached_npz_path": cached_npz_path,
        "requested_trans_ground_axes": str(requested_axes),
        "requested_npz_path": requested_npz_path,
    }
    if cached_schema is None:
        return False, "missing_schema_version", metadata
    if int(cached_schema) not in (2, ROOT_EXPORT_SCHEMA_VERSION):
        return False, "stale_schema_version", metadata
    if not cached_axes:
        return False, "missing_trans_ground_axes", metadata
    if str(cached_axes) != str(requested_axes):
        return False, "trans_ground_axes_mismatch", metadata
    expected_vertical_axis = _expected_vertical_axis_for_ground_axes(requested_axes)
    if not cached_vertical_axis:
        return False, "missing_vertical_axis", metadata
    if str(cached_vertical_axis) != expected_vertical_axis:
        return False, "vertical_axis_mismatch", metadata
    if cached_motion_id != _normalize_motion_id(motion_id):
        return False, "motion_id_mismatch", metadata
    if cached_npz_path != requested_npz_path:
        return False, "npz_path_mismatch", metadata
    return True, None, metadata


def _clearance_rejection_summary(
    min_wall_clearance_m,
    min_obstacle_clearance_m,
    wall_frame_clearances,
    obstacle_frame_clearances,
    min_required_wall_clearance_m,
    min_required_obstacle_clearance_m,
):
    rejected_by_wall_clearance = (
        min_wall_clearance_m is not None
        and float(min_wall_clearance_m) < float(min_required_wall_clearance_m)
    )
    rejected_by_obstacle_clearance = (
        min_obstacle_clearance_m is not None
        and float(min_obstacle_clearance_m) < float(min_required_obstacle_clearance_m)
    )
    rejection_frame_indices = sorted(
        {
            *(
                frame_index
                for frame_index, clearance in wall_frame_clearances
                if clearance is not None and clearance < float(min_required_wall_clearance_m)
            ),
            *(
                frame_index
                for frame_index, clearance in obstacle_frame_clearances
                if clearance is not None and clearance < float(min_required_obstacle_clearance_m)
            ),
        }
    )
    return {
        "rejected_by_wall_clearance": bool(rejected_by_wall_clearance),
        "rejected_by_obstacle_clearance": bool(rejected_by_obstacle_clearance),
        "min_required_wall_clearance_m": float(min_required_wall_clearance_m),
        "min_required_obstacle_clearance_m": float(min_required_obstacle_clearance_m),
        "clearance_rejection_frame_indices": rejection_frame_indices,
    }


def _room_summary(room_record):
    if room_record is None:
        return None
    return {
        "name": room_record.get("name"),
        "semantic_tags": list(room_record.get("semantic_tags", [])),
        "floor_z": room_record.get("floor_z"),
        "ceiling_z": room_record.get("ceiling_z"),
        "bbox": room_record.get("bbox"),
        "floor_polygon_world_xy": room_record.get("floor_polygon_world_xy"),
    }


def _spawn_pose_summary(spawn_index, spawn_pose):
    return {
        "spawn_index": int(spawn_index),
        "room": spawn_pose.get("room"),
        "position_xyz": list(spawn_pose.get("position_xyz", [])),
        "yaw": spawn_pose.get("yaw"),
        "target_object": spawn_pose.get("target_object"),
        "activity_hint": spawn_pose.get("activity_hint"),
        "pose_type": spawn_pose.get("pose_type"),
        "source": spawn_pose.get("source"),
        "support_surface": spawn_pose.get("support_surface"),
    }


def _motion_summary(motion_root_path, payload):
    source = payload.get("source", {})
    return {
        "motion_id": _motion_id_from_payload(payload, fallback_path=motion_root_path),
        "motion_root_path": str(motion_root_path),
        "npz_path": source.get("npz_path"),
        "frame_count": payload.get("frame_count"),
        "mocap_frame_rate": payload.get("mocap_frame_rate"),
    }


def _npz_scalar_to_string(value, fallback="neutral"):
    try:
        if hasattr(value, "item"):
            value = value.item()
    except ValueError:
        pass
    text = str(value or fallback).strip().lower()
    if text in {"male", "female", "neutral"}:
        return text
    return fallback


def _smplx_collision_skeleton_cache_path(cache_dir, motion_id, npz_trans_ground_axes):
    safe_motion_id = _normalize_motion_id(motion_id).replace("/", "_")
    return Path(cache_dir) / f"{safe_motion_id}_smplx_collision_skeleton_{npz_trans_ground_axes}.json"


def _export_smplx_collision_skeleton_from_npz(
    motion_id,
    output_path,
    npz_root=DEFAULT_BEDLAM_NPZ_ROOT,
    smplx_model_dir=DEFAULT_SMPLX_MODEL_DIR,
    npz_trans_ground_axes=DEFAULT_NPZ_TRANS_GROUND_AXES,
    batch_size=256,
):
    try:
        import torch
        import smplx
    except ImportError as exc:
        raise RuntimeError(
            "SMPL-X skeleton collision mode requires optional packages. "
            "Run with: uv run --with shapely --with numpy --with torch --with smplx ..."
        ) from exc

    npz_path = Path(npz_root) / f"{_normalize_motion_id(motion_id)}.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"BEDLAM motion NPZ not found for skeleton export: {npz_path}")
    smplx_model_dir = Path(smplx_model_dir)
    if not smplx_model_dir.is_dir():
        raise FileNotFoundError(f"SMPL-X model dir not found: {smplx_model_dir}")

    payload = np.load(npz_path, allow_pickle=True)
    trans = np.asarray(payload["trans"], dtype=np.float32)
    poses = np.asarray(payload["poses"], dtype=np.float32)
    betas = np.asarray(payload.get("betas", np.zeros(16, dtype=np.float32)), dtype=np.float32)
    gender = _npz_scalar_to_string(payload.get("gender", "neutral"))
    mocap_frame_rate = float(payload.get("mocap_frame_rate", 30.0))
    if trans.ndim != 2 or trans.shape[1] < 3:
        raise RuntimeError(f"Unexpected trans shape in {npz_path}: {trans.shape}")
    if poses.ndim != 2 or poses.shape[1] < 66:
        raise RuntimeError(f"Unexpected poses shape in {npz_path}: {poses.shape}")

    model_batch_size = min(int(batch_size), int(poses.shape[0]))
    model = smplx.create(
        str(smplx_model_dir),
        model_type="smplx",
        gender=gender,
        num_betas=int(betas.shape[0]),
        use_pca=False,
        flat_hand_mean=True,
        batch_size=model_batch_size,
    )
    model.eval()

    global_orient = poses[:, :3]
    initial_yaw = float(_yaw_from_axis_angle(global_orient[0])) if len(global_orient) else 0.0
    c = math.cos(-initial_yaw)
    s = math.sin(-initial_yaw)

    frames = []
    joint_names = list(SMPLX_COLLISION_JOINTS.keys())
    joint_indices = [SMPLX_COLLISION_JOINTS[name] for name in joint_names]
    with torch.no_grad():
        for start in range(0, poses.shape[0], model_batch_size):
            end = min(start + model_batch_size, poses.shape[0])
            chunk = poses[start:end]
            count = int(end - start)
            trans_chunk = trans[start:end, :3]
            if count < model_batch_size:
                pad_count = model_batch_size - count
                chunk = np.concatenate(
                    [chunk, np.repeat(chunk[-1:], pad_count, axis=0)],
                    axis=0,
                )
                trans_chunk = np.concatenate(
                    [trans_chunk, np.repeat(trans_chunk[-1:], pad_count, axis=0)],
                    axis=0,
                )
            kwargs = {
                "global_orient": torch.as_tensor(chunk[:, :3], dtype=torch.float32),
                "body_pose": torch.as_tensor(chunk[:, 3:66], dtype=torch.float32),
                "betas": torch.as_tensor(np.repeat(betas[None, :], model_batch_size, axis=0), dtype=torch.float32),
                "expression": torch.zeros((model_batch_size, 10), dtype=torch.float32),
                "transl": torch.as_tensor(trans_chunk, dtype=torch.float32),
                "return_verts": False,
            }
            if poses.shape[1] >= 75:
                kwargs["jaw_pose"] = torch.as_tensor(chunk[:, 66:69], dtype=torch.float32)
                kwargs["leye_pose"] = torch.as_tensor(chunk[:, 69:72], dtype=torch.float32)
                kwargs["reye_pose"] = torch.as_tensor(chunk[:, 72:75], dtype=torch.float32)
            if poses.shape[1] >= 165:
                kwargs["left_hand_pose"] = torch.as_tensor(chunk[:, 75:120], dtype=torch.float32)
                kwargs["right_hand_pose"] = torch.as_tensor(chunk[:, 120:165], dtype=torch.float32)
            output = model(**kwargs)
            joints = output.joints[:, joint_indices, :].detach().cpu().numpy()
            for local_index in range(count):
                frame_idx = start + local_index
                ground_x, ground_y, vertical, _vertical_axis = _extract_trans_ground_components(
                    joints[local_index],
                    npz_trans_ground_axes,
                )
                ground_x = np.asarray(ground_x, dtype=float) - float(trans[0, 0])
                if str(npz_trans_ground_axes) == "xz":
                    ground_y = np.asarray(ground_y, dtype=float) - float(trans[0, 2])
                    vertical = np.asarray(vertical, dtype=float) - float(trans[0, 1])
                else:
                    ground_y = np.asarray(ground_y, dtype=float) - float(trans[0, 1])
                    vertical = np.asarray(vertical, dtype=float) - float(trans[0, 2])
                rotated_x = c * ground_x - s * ground_y
                rotated_y = s * ground_x + c * ground_y
                frames.append(
                    {
                        "frame_index": int(frame_idx),
                        "time_sec": float(frame_idx / mocap_frame_rate),
                        "joints_m": {
                            joint_name: [
                                float(rotated_x[joint_offset]),
                                float(rotated_y[joint_offset]),
                                float(vertical[joint_offset]),
                            ]
                            for joint_offset, joint_name in enumerate(joint_names)
                        },
                    }
                )

    exported = {
        "source": {
            "type": "BEDLAM/SMPL-X collision skeleton",
            "asset_id": _normalize_motion_id(motion_id),
            "npz_path": str(npz_path),
            "smplx_model_dir": str(smplx_model_dir),
        },
        "schema_version": 2,
        "source_reference": proxy_geometry.source_reference(trans[0, :3], len(trans)),
        "proxy_contract": proxy_geometry.CONTRACT,
        "trans_ground_axes": str(npz_trans_ground_axes),
        "normalization": {
            "first_frame_translation_subtracted": True,
            "first_frame_yaw_neutralized": True,
            "initial_root_yaw_rad": initial_yaw,
        },
        "joint_names": joint_names,
        "segments": [
            {"name": name, "joint_a": joint_a, "joint_b": joint_b, "radius_m": radius_m}
            for name, joint_a, joint_b, radius_m in SMPLX_COLLISION_SEGMENTS
        ],
        "frame_count": int(len(frames)),
        "mocap_frame_rate": mocap_frame_rate,
        "frames": frames,
    }
    _write_json(output_path, exported)
    return exported


def _load_or_export_smplx_collision_skeleton(
    motion_id,
    cache_dir,
    npz_root=DEFAULT_BEDLAM_NPZ_ROOT,
    smplx_model_dir=DEFAULT_SMPLX_MODEL_DIR,
    npz_trans_ground_axes=DEFAULT_NPZ_TRANS_GROUND_AXES,
    batch_size=256,
):
    if cache_dir is None:
        raise RuntimeError("smplx_skeleton mode requires a skeleton cache directory")
    cache_path = _smplx_collision_skeleton_cache_path(cache_dir, motion_id, npz_trans_ground_axes)
    if cache_path.is_file():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if int(payload.get("schema_version", 0)) >= 1:
            return payload
    return _export_smplx_collision_skeleton_from_npz(
        motion_id,
        cache_path,
        npz_root=npz_root,
        smplx_model_dir=smplx_model_dir,
        npz_trans_ground_axes=npz_trans_ground_axes,
        batch_size=batch_size,
    )


def _transform_skeleton_frames_to_spawn(payload, spawn_pose):
    return proxy_geometry.world_skeleton_frames(
        payload, list(spawn_pose.get("position_xyz") or [0., 0., 0.]),
        float(spawn_pose.get("yaw") or 0.)
    )


def _load_allowed_motion_ids(motion_set_mode, motion_whitelist_path):
    motion_set_mode = str(motion_set_mode or "all")
    if motion_set_mode == "all":
        return None, {
            "motion_set_mode": motion_set_mode,
            "source_path": None,
            "motion_id_count": None,
            "motion_ids": None,
            "motion_ids_by_identity": None,
        }
    if motion_set_mode not in {"starterpack_only", "training_full"}:
        raise RuntimeError(f"Unsupported motion set mode: {motion_set_mode}")
    whitelist_path = Path(motion_whitelist_path)
    payload = json.loads(whitelist_path.read_text(encoding="utf-8"))
    allowed = set()
    by_identity = {}
    for identity, motions in sorted(payload.items()):
        ids = [f"{identity}_{motion}" for motion in motions]
        by_identity[identity] = ids
        allowed.update(ids)
    return allowed, {
        "motion_set_mode": motion_set_mode,
        "source_path": str(whitelist_path),
        "motion_id_count": len(allowed),
        "motion_ids": sorted(allowed),
        "motion_ids_by_identity": by_identity,
    }


def _normalize_motion_id(value):
    motion_id = str(value or "")
    suffix = "_root_trajectory"
    if motion_id.endswith(suffix):
        return motion_id[: -len(suffix)]
    return motion_id


def _motion_identity(value):
    motion_id = _normalize_motion_id(value)
    parts = motion_id.split("_")
    return "_".join(parts[:3]) if len(parts) >= 3 else motion_id


def _filter_motion_root_paths_by_allowed_ids(motion_root_paths, allowed_motion_ids):
    if allowed_motion_ids is None:
        return list(motion_root_paths), {"kept": len(motion_root_paths), "dropped": 0, "dropped_motion_ids": []}
    kept = []
    dropped_ids = []
    for motion_root_path in motion_root_paths:
        payload = _load_motion_root_json(motion_root_path)
        motion_id = _motion_id_from_payload(payload, fallback_path=motion_root_path)
        if motion_id in allowed_motion_ids:
            kept.append(Path(motion_root_path))
        else:
            dropped_ids.append(motion_id)
    return kept, {
        "kept": len(kept),
        "dropped": len(dropped_ids),
        "dropped_motion_ids": sorted(dropped_ids),
    }


def _motion_ids_by_identity(motion_ids):
    grouped = defaultdict(list)
    for motion_id in sorted(_normalize_motion_id(motion_id) for motion_id in (motion_ids or [])):
        grouped[_motion_identity(motion_id)].append(motion_id)
    return dict(grouped)


def _select_motion_ids_for_testing(
    motion_ids,
    max_motion_roots_tested=None,
    motion_root_selection_seed=0,
    prefer_identity_diversity=False,
):
    normalized = sorted({_normalize_motion_id(motion_id) for motion_id in (motion_ids or [])})
    if max_motion_roots_tested is None or int(max_motion_roots_tested) <= 0:
        return list(normalized)
    max_motion_roots_tested = int(max_motion_roots_tested)
    if len(normalized) <= max_motion_roots_tested:
        return list(normalized)

    rng = random.Random(int(motion_root_selection_seed))
    if not prefer_identity_diversity:
        shuffled = list(normalized)
        rng.shuffle(shuffled)
        return sorted(shuffled[:max_motion_roots_tested])

    grouped = _motion_ids_by_identity(normalized)
    identity_keys = list(grouped.keys())
    rng.shuffle(identity_keys)
    for identity in identity_keys:
        rng.shuffle(grouped[identity])

    selected = []
    seen = set()
    while len(selected) < max_motion_roots_tested:
        progress = False
        for identity in identity_keys:
            motions = grouped[identity]
            while motions and motions[0] in seen:
                motions.pop(0)
            if not motions:
                continue
            motion_id = motions.pop(0)
            if motion_id in seen:
                continue
            selected.append(motion_id)
            seen.add(motion_id)
            progress = True
            if len(selected) >= max_motion_roots_tested:
                break
        if not progress:
            break
    return sorted(selected)


def _build_auto_motion_root_paths(
    motion_ids,
    output_dir,
    npz_root=DEFAULT_BEDLAM_NPZ_ROOT,
    npz_trans_ground_axes=DEFAULT_NPZ_TRANS_GROUND_AXES,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    kept_paths = []
    missing_npz_motion_ids = []
    exported_motion_ids = []
    root_cache_diagnostics = []
    for motion_id in motion_ids:
        npz_path = Path(npz_root) / f"{motion_id}.npz"
        if not npz_path.is_file():
            missing_npz_motion_ids.append(motion_id)
            continue
        output_json = output_dir / f"{motion_id}_root_trajectory.json"
        root_cache_hit, reexport_reason, cache_metadata = _root_cache_validation(
            motion_id,
            output_json,
            npz_path,
            npz_trans_ground_axes,
        )
        if not root_cache_hit:
            export_motion_root_from_npz(
                motion_id,
                output_json,
                npz_root=npz_root,
                npz_trans_ground_axes=npz_trans_ground_axes,
            )
        root_cache_diagnostics.append(
            {
                "motion_id": motion_id,
                "root_cache_hit": bool(root_cache_hit),
                "root_cache_reexported": not bool(root_cache_hit),
                "root_cache_reexport_reason": reexport_reason,
                **cache_metadata,
                "output_json": str(output_json),
            }
        )
        kept_paths.append(output_json)
        exported_motion_ids.append(motion_id)
    return kept_paths, {
        "requested_motion_ids": len(list(motion_ids)),
        "exported_motion_ids": sorted(exported_motion_ids),
        "exported_count": len(exported_motion_ids),
        "missing_npz_motion_ids": sorted(missing_npz_motion_ids),
        "missing_npz_count": len(missing_npz_motion_ids),
        "npz_root": str(npz_root),
        "npz_trans_ground_axes": str(npz_trans_ground_axes),
        "output_dir": str(output_dir),
        "root_export_schema_version": int(ROOT_EXPORT_SCHEMA_VERSION),
        "root_cache_diagnostics": root_cache_diagnostics,
    }


def _resolve_motion_root_paths(
    explicit_motion_root_paths,
    allowed_motion_ids,
    output_dir,
    motion_set_mode,
    max_motion_roots_tested=None,
    motion_root_selection_seed=0,
    prefer_identity_diversity=False,
    npz_root=DEFAULT_BEDLAM_NPZ_ROOT,
    npz_trans_ground_axes=DEFAULT_NPZ_TRANS_GROUND_AXES,
):
    explicit_motion_root_paths = list(explicit_motion_root_paths or [])
    report = {
        "motion_set_mode": motion_set_mode,
        "explicit_motion_root_count": len(explicit_motion_root_paths),
        "max_motion_roots_tested": None if max_motion_roots_tested is None else int(max_motion_roots_tested),
        "motion_root_selection_seed": int(motion_root_selection_seed),
        "prefer_identity_diversity": bool(prefer_identity_diversity),
        "selection_source": None,
        "selected_motion_ids": [],
        "auto_export": None,
    }

    if explicit_motion_root_paths:
        motion_rows = []
        for motion_root_path in explicit_motion_root_paths:
            payload = _load_motion_root_json(motion_root_path)
            motion_rows.append(
                {
                    "motion_id": _normalize_motion_id(
                        _motion_id_from_payload(payload, fallback_path=motion_root_path)
                    ),
                    "path": Path(motion_root_path),
                }
            )
        available_ids = [row["motion_id"] for row in motion_rows]
        selected_ids = _select_motion_ids_for_testing(
            available_ids,
            max_motion_roots_tested=max_motion_roots_tested,
            motion_root_selection_seed=motion_root_selection_seed,
            prefer_identity_diversity=prefer_identity_diversity,
        )
        selected_set = set(selected_ids)
        selected_paths = [row["path"] for row in motion_rows if row["motion_id"] in selected_set]
        report["selection_source"] = "explicit_motion_roots"
        report["selected_motion_ids"] = selected_ids
        report["selected_count"] = len(selected_paths)
        return selected_paths, report

    if motion_set_mode in {"starterpack_only", "training_full"} and allowed_motion_ids:
        selected_ids = _select_motion_ids_for_testing(
            sorted(allowed_motion_ids),
            max_motion_roots_tested=max_motion_roots_tested,
            motion_root_selection_seed=motion_root_selection_seed,
            prefer_identity_diversity=prefer_identity_diversity,
        )
        auto_root_dir = Path(output_dir) / "_auto_motion_roots"
        selected_paths, auto_report = _build_auto_motion_root_paths(
            selected_ids,
            auto_root_dir,
            npz_root=npz_root,
            npz_trans_ground_axes=npz_trans_ground_axes,
        )
        report["selection_source"] = f"{motion_set_mode}_auto_export"
        report["selected_motion_ids"] = selected_ids
        report["selected_count"] = len(selected_paths)
        report["auto_export"] = auto_report
        report["npz_trans_ground_axes"] = str(npz_trans_ground_axes)
        return selected_paths, report

    report["selection_source"] = "none"
    report["selected_count"] = 0
    return [], report


def _filter_valid_by_room_by_allowed_motion_ids(valid_by_room, allowed_motion_ids):
    if allowed_motion_ids is None:
        return dict(valid_by_room)
    return {
        room_name: [
            row for row in rows
            if _normalize_motion_id(row.get("motion_id")) in allowed_motion_ids
        ]
        for room_name, rows in valid_by_room.items()
    }


def _filter_valid_groups_by_room_by_allowed_motion_ids(valid_groups_by_room, allowed_motion_ids):
    if allowed_motion_ids is None:
        return dict(valid_groups_by_room)
    return {
        room_name: [
            group for group in groups
            if all(
                _normalize_motion_id(human.get("motion_id")) in allowed_motion_ids
                for human in group.get("humans", [])
            )
        ]
        for room_name, groups in valid_groups_by_room.items()
    }


def _motion_distribution_from_single_pairs(valid_by_room):
    counts = defaultdict(int)
    by_identity = defaultdict(int)
    for rows in valid_by_room.values():
        for row in rows:
            motion_id = _normalize_motion_id(row.get("motion_id"))
            counts[motion_id] += 1
            by_identity["_".join(motion_id.split("_")[:3])] += 1
    return {
        "motion_ids": dict(sorted(counts.items())),
        "identities": dict(sorted(by_identity.items())),
    }


def _parse_spawn_yaw_sweep_deg(value):
    text = str(value or "0").strip()
    if not text:
        return [0.0]
    parsed = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        parsed.append(float(token))
    if not parsed:
        return [0.0]
    unique = sorted({float(item) for item in parsed})
    if 0.0 not in unique:
        unique.insert(0, 0.0)
    return unique


def _xy_polygon_points(record, key):
    polygon = (record or {}).get(key, []) or []
    if isinstance(polygon, dict):
        polygon = polygon.get("exterior") or polygon.get("coordinates") or []
        if (
            isinstance(polygon, list)
            and len(polygon) == 1
            and isinstance(polygon[0], list)
            and polygon[0]
            and isinstance(polygon[0][0], (list, tuple))
        ):
            polygon = polygon[0]
    points = []
    for item in polygon:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        try:
            x = float(item[0])
            y = float(item[1])
        except (TypeError, ValueError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            points.append((x, y))
    return points


def _point_segment_distance_xy(point_xy, a_xy, b_xy):
    px, py = float(point_xy[0]), float(point_xy[1])
    ax, ay = float(a_xy[0]), float(a_xy[1])
    bx, by = float(b_xy[0]), float(b_xy[1])
    abx = bx - ax
    aby = by - ay
    denom = abx * abx + aby * aby
    if denom <= 1e-12:
        return float(math.hypot(px - ax, py - ay))
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / denom))
    cx = ax + t * abx
    cy = ay + t * aby
    return float(math.hypot(px - cx, py - cy))


def _point_on_segment_xy(point_xy, a_xy, b_xy, eps=1e-9):
    return _point_segment_distance_xy(point_xy, a_xy, b_xy) <= float(eps)


def _point_in_polygon_xy(point_xy, polygon_points):
    points = list(polygon_points or [])
    if len(points) < 3:
        return False
    px, py = float(point_xy[0]), float(point_xy[1])
    inside = False
    for index, a_xy in enumerate(points):
        b_xy = points[(index + 1) % len(points)]
        if _point_on_segment_xy((px, py), a_xy, b_xy):
            return True
        ax, ay = a_xy
        bx, by = b_xy
        crosses = (ay > py) != (by > py)
        if crosses:
            x_at_y = (bx - ax) * (py - ay) / (by - ay) + ax
            if px < x_at_y:
                inside = not inside
    return bool(inside)


def _point_polygon_boundary_distance_xy(point_xy, polygon_points):
    points = list(polygon_points or [])
    if len(points) < 2:
        return None
    return min(
        _point_segment_distance_xy(point_xy, points[index], points[(index + 1) % len(points)])
        for index in range(len(points))
    )


def _point_polygon_clearance_xy(point_xy, polygon_points, radius_m=0.0):
    boundary_distance = _point_polygon_boundary_distance_xy(point_xy, polygon_points)
    if boundary_distance is None:
        return None
    if _point_in_polygon_xy(point_xy, polygon_points):
        return float(boundary_distance) - float(radius_m)
    return -float(boundary_distance) - float(radius_m)


def _point_clearance_to_obstacles_m(room_obstacles, point_xy):
    best = None
    for obstacle in room_obstacles:
        if _is_rug_obstacle(obstacle):
            continue
        polygon_points = _xy_polygon_points(obstacle, "footprint_world_xy")
        if len(polygon_points) < 3:
            continue
        boundary_distance = _point_polygon_boundary_distance_xy(point_xy, polygon_points)
        if boundary_distance is None:
            continue
        distance = 0.0 if _point_in_polygon_xy(point_xy, polygon_points) else float(boundary_distance)
        best = distance if best is None else min(best, distance)
    return best


def _polygon_from_xy_points(points):
    try:
        polygon = Polygon([(float(x), float(y)) for x, y in points or []])
        if polygon.is_empty or not polygon.is_valid:
            return None
        return polygon
    except Exception:
        return None


def _bounds_square_points_xy(point_xy, half_extent_m):
    x, y = float(point_xy[0]), float(point_xy[1])
    h = max(0.0, float(half_extent_m))
    return [
        (x - h, y - h),
        (x - h, y + h),
        (x + h, y + h),
        (x + h, y - h),
    ]


def _bounds_square_clearance_to_room_m(room_boundary, point_xy, half_extent_m):
    if isinstance(room_boundary, (list, tuple)):
        polygon_points = list(room_boundary)
    elif room_boundary is not None:
        try:
            polygon_points = list(room_boundary.exterior.coords)
        except Exception:
            polygon_points = []
    else:
        polygon_points = []
    if len(polygon_points) < 3:
        return None, [], []
    corners = _bounds_square_points_xy(point_xy, half_extent_m)
    corner_clearances = []
    outside_corners = []
    for corner in corners:
        clearance = _point_polygon_clearance_xy(corner, polygon_points, radius_m=0.0)
        corner_clearances.append(clearance)
        if clearance is None or clearance < 0.0:
            outside_corners.append([float(corner[0]), float(corner[1])])
    valid_clearances = [value for value in corner_clearances if value is not None]
    min_clearance = min(valid_clearances) if valid_clearances else None
    return min_clearance, outside_corners, corners


def _bounds_square_clearance_to_obstacles_m(
    room_obstacles,
    point_xy,
    half_extent_m,
    z_min_m,
    z_max_m,
    support_surface_name=None,
):
    center_xy = (float(point_xy[0]), float(point_xy[1]))
    half_extent_m = max(0.0, float(half_extent_m))
    square_points = _bounds_square_points_xy(center_xy, half_extent_m)
    if half_extent_m <= 0.0:
        return None, [], []

    def _point_square_distance_m(query_xy):
        dx = abs(float(query_xy[0]) - center_xy[0]) - half_extent_m
        dy = abs(float(query_xy[1]) - center_xy[1]) - half_extent_m
        outside_dx = max(float(dx), 0.0)
        outside_dy = max(float(dy), 0.0)
        if dx <= 0.0 and dy <= 0.0:
            return 0.0
        return float(math.hypot(outside_dx, outside_dy))

    min_clearance = None
    collision_labels = []
    collision_types = []
    for obstacle in room_obstacles:
        if support_surface_name and obstacle.get("object_name") == support_surface_name:
            continue
        if _is_rug_obstacle(obstacle):
            continue
        polygon_points = _xy_polygon_points(obstacle, "footprint_world_xy")
        if len(polygon_points) < 3:
            continue
        z_min = obstacle.get("z_min")
        z_max = obstacle.get("z_max")
        if z_min is not None and z_max is not None:
            z_min = float(z_min)
            z_max = float(z_max)
            if z_max < float(z_min_m) or z_min > float(z_max_m):
                continue
        corner_inside = any(_point_in_polygon_xy(corner, polygon_points) for corner in square_points)
        center_inside = _point_in_polygon_xy(center_xy, polygon_points)
        obstacle_vertex_inside_square = any(_point_square_distance_m(vertex) <= 0.0 for vertex in polygon_points)
        intersects = bool(corner_inside or center_inside or obstacle_vertex_inside_square)
        if intersects:
            distance_m = 0.0
        else:
            distances = []
            for corner in square_points:
                boundary_distance = _point_polygon_boundary_distance_xy(corner, polygon_points)
                if boundary_distance is not None:
                    distances.append(float(boundary_distance))
            for vertex in polygon_points:
                distances.append(_point_square_distance_m(vertex))
            if not distances:
                continue
            distance_m = float(min(distances))
        min_clearance = distance_m if min_clearance is None else min(min_clearance, distance_m)
        if intersects:
            collision_labels.append(str(obstacle.get("object_name")))
            collision_types.append(str(obstacle.get("category_hint")))
    return min_clearance, collision_labels, collision_types


def _room_safe_core_xy(
    metadata,
    room_record,
    grid_resolution=18,
    random_samples=160,
    seed=0,
):
    room_name = str((room_record or {}).get("name"))
    polygon_points = _xy_polygon_points(room_record, "floor_polygon_world_xy")
    if len(polygon_points) < 3:
        return _room_metadata_centroid_xy(room_record), {"method": "metadata_centroid_fallback"}
    min_x = min(point[0] for point in polygon_points)
    max_x = max(point[0] for point in polygon_points)
    min_y = min(point[1] for point in polygon_points)
    max_y = max(point[1] for point in polygon_points)
    room_obstacles = _find_room_obstacles(metadata, room_name)
    rng = random.Random(f"{int(seed)}::{room_name}::safe_core")
    candidates = []
    grid_resolution = max(3, int(grid_resolution))
    for ix in range(grid_resolution):
        for iy in range(grid_resolution):
            x = min_x + (max_x - min_x) * ((ix + 0.5) / float(grid_resolution))
            y = min_y + (max_y - min_y) * ((iy + 0.5) / float(grid_resolution))
            candidates.append((float(x), float(y), "grid"))
    for _ in range(max(0, int(random_samples))):
        candidates.append((float(rng.uniform(min_x, max_x)), float(rng.uniform(min_y, max_y)), "random"))

    best = None
    rejected = Counter()
    for x, y, source in candidates:
        point_xy = (x, y)
        if not _point_in_polygon_xy(point_xy, polygon_points):
            rejected["outside_room_polygon"] += 1
            continue
        wall_clearance = _point_polygon_clearance_xy(point_xy, polygon_points, radius_m=0.0)
        obstacle_clearance = _point_clearance_to_obstacles_m(room_obstacles, point_xy)
        if wall_clearance is None:
            rejected["missing_wall_clearance"] += 1
            continue
        if obstacle_clearance is not None and obstacle_clearance <= 0.0:
            rejected["inside_obstacle"] += 1
            continue
        # This approximates a Voronoi/medial-axis preference: maximize clearance to
        # the closest blocking boundary, with a small bias toward wall clearance.
        safe_clearance = min(float(wall_clearance), float("inf") if obstacle_clearance is None else float(obstacle_clearance))
        score = float(safe_clearance) + 0.15 * float(wall_clearance)
        row = {
            "xy": [float(x), float(y)],
            "score": float(score),
            "wall_clearance_m": float(wall_clearance),
            "obstacle_clearance_m": None if obstacle_clearance is None else float(obstacle_clearance),
            "source": source,
        }
        if best is None or row["score"] > best["score"]:
            best = row
    if best is None:
        return _room_metadata_centroid_xy(room_record), {
            "method": "metadata_centroid_fallback",
            "rejected_counts": dict(sorted(rejected.items())),
        }
    return (float(best["xy"][0]), float(best["xy"][1])), {
        "method": "clearance_sampled_safe_core",
        "grid_resolution": int(grid_resolution),
        "random_samples": int(random_samples),
        "candidate_count": len(candidates),
        "rejected_counts": dict(sorted(rejected.items())),
        **best,
    }


def _is_rug_obstacle(obstacle):
    text = " ".join(
        [
            str((obstacle or {}).get("object_name") or ""),
            str((obstacle or {}).get("category_hint") or ""),
            " ".join(str(item) for item in ((obstacle or {}).get("semantic_tags") or [])),
        ]
    ).lower()
    return "rugfactory" in text or "rug" in text or "carpet" in text


def _rug_support_surface_row(obstacle, support_margin_m):
    polygon_points = _xy_polygon_points(obstacle, "footprint_world_xy")
    if len(polygon_points) < 3:
        return None
    return {
        "type": "rug",
        "object_name": obstacle.get("object_name"),
        "room": obstacle.get("room"),
        "footprint_world_xy": [[float(x), float(y)] for x, y in polygon_points],
        "z_min": obstacle.get("z_min"),
        "z_max": obstacle.get("z_max"),
        "support_margin_m": float(support_margin_m),
    }


def _support_surface_stay_on_report(spawn_pose, transformed_frames):
    support = (spawn_pose or {}).get("support_surface") or {}
    if str(support.get("type") or "") != "rug":
        return None
    polygon_points = _xy_polygon_points(support, "footprint_world_xy")
    if len(polygon_points) < 3:
        return {
            "support_type": "rug",
            "support_object_name": support.get("object_name"),
            "valid": False,
            "reason": "support_surface_missing_polygon",
        }
    margin_m = float(support.get("support_margin_m", 0.0) or 0.0)
    outside_frames = []
    min_clearance_m = None
    min_clearance_frame = None
    for frame in transformed_frames or []:
        frame_index = int(frame.get("frame_index", 0))
        point_xy = (float(frame["world_x_m"]), float(frame["world_y_m"]))
        clearance_m = _point_polygon_clearance_xy(point_xy, polygon_points, radius_m=margin_m)
        if min_clearance_m is None or float(clearance_m) < float(min_clearance_m):
            min_clearance_m = float(clearance_m)
            min_clearance_frame = frame_index
        if clearance_m < 0.0:
            outside_frames.append(frame_index)
    return {
        "support_type": "rug",
        "support_object_name": support.get("object_name"),
        "valid": len(outside_frames) == 0,
        "reason": None if len(outside_frames) == 0 else "trajectory_leaves_rug_support_surface",
        "support_margin_m": margin_m,
        "min_support_clearance_m": min_clearance_m,
        "min_support_clearance_frame": min_clearance_frame,
        "outside_support_frame_indices": outside_frames[:50],
        "outside_support_frame_count": len(outside_frames),
    }


def _point_clearance_to_room_boundary_m(room_poly, point_xy):
    if room_poly is None or room_poly.is_empty:
        return None
    try:
        polygon_points = list(room_poly.exterior.coords)
    except Exception:
        return None
    clearance = _point_polygon_clearance_xy(point_xy, polygon_points, radius_m=0.0)
    if clearance is None or clearance < 0.0:
        return None
    return float(clearance)


def _room_centroid_xy(room_poly):
    centroid = room_poly.centroid
    return (float(centroid.x), float(centroid.y))


def _room_metadata_centroid_xy(room_record):
    polygon = _xy_polygon_points(room_record, "floor_polygon_world_xy")
    points = []
    for x, y in polygon:
        if math.isfinite(x) and math.isfinite(y):
            points.append((float(x), float(y)))
    if points:
        return (
            sum(point[0] for point in points) / float(len(points)),
            sum(point[1] for point in points) / float(len(points)),
        )

    bbox = room_record.get("bbox") or {}
    min_xy = bbox.get("min") or bbox.get("min_xyz") or bbox.get("min_xy")
    max_xy = bbox.get("max") or bbox.get("max_xyz") or bbox.get("max_xy")
    if (
        isinstance(min_xy, (list, tuple))
        and isinstance(max_xy, (list, tuple))
        and len(min_xy) >= 2
        and len(max_xy) >= 2
    ):
        return (
            0.5 * (float(min_xy[0]) + float(max_xy[0])),
            0.5 * (float(min_xy[1]) + float(max_xy[1])),
        )
    return None


def _angle_diff_deg(left_deg, right_deg):
    return abs((float(left_deg) - float(right_deg) + 180.0) % 360.0 - 180.0)


def _spawn_yaw_priority_score(
    metadata,
    spawn_pose,
    mode="room_center",
    near_wall_m=1.0,
    bedlam_forward_yaw_offset_deg=0.0,
):
    mode = str(mode or "none").strip().lower()
    if mode in ("none", "off", "disabled"):
        return 0.0, {"enabled": False}
    position = spawn_pose.get("position_xyz") or []
    if len(position) < 2:
        return 0.0, {"enabled": False, "reason": "missing_spawn_position"}
    room_name = str(spawn_pose.get("room"))
    room_record = _find_room(metadata, room_name)
    if room_record is None:
        return 0.0, {"enabled": False, "reason": "missing_room_record"}
    room_poly = _room_polygon(room_record)
    spawn_xy = (float(position[0]), float(position[1]))
    center_xy, safe_core_report = _room_safe_core_xy(metadata, room_record)
    if center_xy is None and room_poly is not None and not room_poly.is_empty:
        center_xy = _room_centroid_xy(room_poly)
    if center_xy is None:
        return 0.0, {"enabled": False, "reason": "missing_center"}
    yaw_deg = math.degrees(float(spawn_pose.get("yaw") or 0.0))
    desired_yaw_deg = math.degrees(
        math.atan2(float(center_xy[1]) - float(spawn_xy[1]), float(center_xy[0]) - float(spawn_xy[0]))
    ) + float(bedlam_forward_yaw_offset_deg)
    yaw_error_deg = _angle_diff_deg(yaw_deg, desired_yaw_deg)
    wall_clearance_m = _point_clearance_to_room_boundary_m(room_poly, spawn_xy)
    near_wall_weight = 1.0
    if wall_clearance_m is not None and float(near_wall_m) > 1e-6:
        near_wall_weight = max(0.0, min(1.0, (float(near_wall_m) - float(wall_clearance_m)) / float(near_wall_m)))
    direction_score = 1.0 - min(180.0, float(yaw_error_deg)) / 180.0
    score = float(direction_score) * (0.25 + 0.75 * float(near_wall_weight))
    return score, {
        "enabled": True,
        "mode": mode,
        "room": room_name,
        "spawn_xy": [float(spawn_xy[0]), float(spawn_xy[1])],
        "center_xy": [float(center_xy[0]), float(center_xy[1])],
        "center_target": "safe_core",
        "safe_core_report": safe_core_report,
        "yaw_deg": float(yaw_deg),
        "desired_yaw_deg": float(desired_yaw_deg),
        "yaw_error_deg": float(yaw_error_deg),
        "wall_clearance_m": None if wall_clearance_m is None else float(wall_clearance_m),
        "near_wall_m": float(near_wall_m),
        "near_wall_weight": float(near_wall_weight),
        "score": float(score),
    }


def _motion_path_metrics_from_payload(payload):
    frames = list(payload.get("frames", []))
    if len(frames) < 2:
        return {
            "path_length_m": 0.0,
            "max_displacement_from_start_m": 0.0,
        }
    path_length = 0.0
    max_displacement = 0.0
    start_x = float(frames[0].get("root_x_m", 0.0))
    start_y = float(frames[0].get("root_y_m", 0.0))
    prev_x = start_x
    prev_y = start_y
    for frame in frames[1:]:
        x = float(frame.get("root_x_m", 0.0))
        y = float(frame.get("root_y_m", 0.0))
        path_length += float(math.hypot(x - prev_x, y - prev_y))
        max_displacement = max(max_displacement, float(math.hypot(x - start_x, y - start_y)))
        prev_x = x
        prev_y = y
    return {
        "path_length_m": float(path_length),
        "max_displacement_from_start_m": float(max_displacement),
    }


def _path_length_bin_label(path_length_m):
    for lo, hi in zip(PATH_LENGTH_BINS_M[:-1], PATH_LENGTH_BINS_M[1:]):
        if path_length_m < hi:
            hi_label = "inf" if math.isinf(hi) else f"{hi:g}"
            return f"[{lo:g},{hi_label})"
    return "[8,inf)"


def _distribution_summary(values):
    values = [float(value) for value in values]
    if not values:
        return {
            "count": 0,
            "min": None,
            "median": None,
            "mean": None,
            "max": None,
        }
    return {
        "count": len(values),
        "min": float(min(values)),
        "median": float(median(values)),
        "mean": float(sum(values) / len(values)),
        "max": float(max(values)),
    }


def _parse_float_list(value):
    return [float(token.strip()) for token in str(value or "").split(",") if token.strip()]


def _camera_distance_bin_label(distance_m, bin_edges):
    edges = list(bin_edges)
    if len(edges) < 2:
        return "all"
    for left, right in zip(edges[:-1], edges[1:]):
        if float(left) <= float(distance_m) < float(right):
            right_label = "inf" if right >= 999.0 else f"{right:g}"
            return f"[{left:g},{right_label})"
    return f"[{edges[-2]:g},{edges[-1]:g})"


def _azimuth_bin_label(azimuth_deg, bin_count=DEFAULT_AZIMUTH_BIN_COUNT):
    bin_count = max(1, int(bin_count))
    azimuth_deg = float(azimuth_deg) % 360.0
    bin_width = 360.0 / float(bin_count)
    bin_index = int(azimuth_deg // bin_width) % bin_count
    start = bin_index * bin_width
    end = start + bin_width
    return f"[{start:.0f},{end:.0f})"


def _scale_bin_label(distance_m, thresholds_m=DEFAULT_SCALE_BIN_THRESHOLDS_M):
    distance_m = float(distance_m)
    t0, t1, t2, t3 = [float(v) for v in thresholds_m]
    if distance_m < t0:
        return "extreme_close"
    if distance_m < t1:
        return "close"
    if distance_m < t2:
        return "medium"
    if distance_m < t3:
        return "far"
    return "tiny"


def _seam_bin_label(seam_distance_deg, near_seam_threshold_deg=20.0):
    seam_distance_deg = float(seam_distance_deg)
    near = float(near_seam_threshold_deg)
    if seam_distance_deg <= near:
        return "near_seam"
    if seam_distance_deg <= 2.0 * near:
        return "mid_seam"
    return "far_from_seam"


def _camera_proxy_for_room(metadata, room_name):
    room_record = _find_room(metadata, room_name)
    if room_record is None:
        return None
    proxy_xy = _room_metadata_centroid_xy(room_record)
    if proxy_xy is None:
        return None
    return {
        "proxy_type": "room_metadata_centroid",
        "room": room_name,
        "position_xy_m": [float(proxy_xy[0]), float(proxy_xy[1])],
        "floor_z_m": float(room_record.get("floor_z") or 0.0),
    }


def _human_spatial_camera_features(
    human_position_xyz_m,
    camera_proxy,
    distance_bins_m,
    near_seam_threshold_deg=20.0,
    azimuth_bin_count=DEFAULT_AZIMUTH_BIN_COUNT,
    scale_bin_thresholds_m=DEFAULT_SCALE_BIN_THRESHOLDS_M,
):
    camera_xy = camera_proxy["position_xy_m"]
    hx = float(human_position_xyz_m[0])
    hy = float(human_position_xyz_m[1])
    dx = hx - float(camera_xy[0])
    dy = hy - float(camera_xy[1])
    distance_m = float(math.hypot(dx, dy))
    azimuth_deg = float((math.degrees(math.atan2(dy, dx)) + 360.0) % 360.0)
    erp_u = azimuth_deg / 360.0
    seam_distance_deg = min(azimuth_deg, 360.0 - azimuth_deg)
    distance_bin = _camera_distance_bin_label(distance_m, distance_bins_m)
    azimuth_bin = _azimuth_bin_label(azimuth_deg, azimuth_bin_count)
    azimuth_bin_8 = _azimuth_bin_label(azimuth_deg, DEFAULT_AZIMUTH_BIN_COUNT)
    azimuth_bin_12 = _azimuth_bin_label(azimuth_deg, DEFAULT_AZIMUTH_BIN_COUNT_FINE)
    estimated_bbox_scale = float(CAPSULE_HEIGHT_M / max(distance_m, 1e-6))
    scale_bin = _scale_bin_label(distance_m, scale_bin_thresholds_m)
    seam_crossing_risk = bool(
        seam_distance_deg <= max(10.0, float(near_seam_threshold_deg) * 0.5)
        and distance_m < 3.0
    )
    return {
        "distance_to_camera_m": distance_m,
        "azimuth_relative_to_camera_deg": azimuth_deg,
        "longitude_deg": azimuth_deg,
        "erp_u_center_normalized": erp_u,
        "erp_longitude_deg": azimuth_deg,
        "seam_distance_deg": seam_distance_deg,
        "near_seam_bool": bool(seam_distance_deg <= float(near_seam_threshold_deg)),
        "seam_crossing_risk_bool": seam_crossing_risk,
        "seam_bin": _seam_bin_label(seam_distance_deg, near_seam_threshold_deg),
        "distance_bin": distance_bin,
        "azimuth_bin": azimuth_bin,
        "azimuth_bin_8": azimuth_bin_8,
        "azimuth_bin_12": azimuth_bin_12,
        "apparent_scale_proxy": float(1.0 / max(distance_m, 1e-6)),
        "estimated_bbox_scale": estimated_bbox_scale,
        "scale_bin": scale_bin,
        "bbox_height_px_est": None,
        "bbox_area_ratio_est": None,
        "truncation_risk_bool": bool(seam_crossing_risk and distance_m < 1.5),
        "close_camera_bool": bool(distance_m < 1.5),
        "extreme_close_bool": bool(distance_m < 1.0),
        "far_camera_bool": bool(distance_m > 3.0),
    }


def _multi_human_occlusion_risk_score(human_features):
    best = 0.0
    for left, right in combinations(human_features, 2):
        azimuth_gap = abs(float(left["azimuth_relative_to_camera_deg"]) - float(right["azimuth_relative_to_camera_deg"]))
        azimuth_gap = min(azimuth_gap, 360.0 - azimuth_gap)
        distance_gap = abs(float(left["distance_to_camera_m"]) - float(right["distance_to_camera_m"]))
        if azimuth_gap < 20.0:
            best = max(best, float((20.0 - azimuth_gap) / 20.0) * float(min(distance_gap, 3.0) / 3.0))
    return float(best)


def _scene_spatial_camera_summary(
    metadata,
    room_name,
    humans,
    distance_bins_m,
    near_seam_threshold_deg=20.0,
    azimuth_bin_count=DEFAULT_AZIMUTH_BIN_COUNT,
    scale_bin_thresholds_m=DEFAULT_SCALE_BIN_THRESHOLDS_M,
):
    camera_proxy = _camera_proxy_for_room(metadata, room_name)
    if camera_proxy is None:
        return {
            "camera_proxy_available": False,
            "camera_proxy": None,
            "per_human": [],
        }
    per_human = []
    for human_index, human in enumerate(humans):
        position_xyz = human.get("position_xyz_m") or human.get("position_xyz") or []
        if len(position_xyz) < 2:
            continue
        features = _human_spatial_camera_features(
            position_xyz,
            camera_proxy,
            distance_bins_m=distance_bins_m,
            near_seam_threshold_deg=near_seam_threshold_deg,
            azimuth_bin_count=azimuth_bin_count,
            scale_bin_thresholds_m=scale_bin_thresholds_m,
        )
        per_human.append(
            {
                "human_index": int(human_index),
                "motion_id": human.get("motion_id"),
                "position_xyz_m": list(position_xyz),
                **features,
            }
        )
    distances = [float(row["distance_to_camera_m"]) for row in per_human]
    distance_bins = sorted({row["distance_bin"] for row in per_human})
    azimuth_bins = sorted({row["azimuth_bin"] for row in per_human})
    scale_bins = sorted({row["scale_bin"] for row in per_human})
    has_close = any(bool(row["close_camera_bool"]) for row in per_human)
    has_far = any(bool(row["far_camera_bool"]) for row in per_human)
    has_near_seam = any(bool(row["near_seam_bool"]) for row in per_human)
    seam_crossing_risk_count = sum(1 for row in per_human if row["seam_crossing_risk_bool"])
    has_multi_depth = (max(distances) - min(distances) >= 1.0) if distances else False
    occlusion_risk = _multi_human_occlusion_risk_score(per_human)
    azimuth_values = [float(row["azimuth_relative_to_camera_deg"]) for row in per_human]
    min_pairwise_azimuth_sep = None
    if len(azimuth_values) >= 2:
        min_pairwise_azimuth_sep = min(
            min(abs(a - b), 360.0 - abs(a - b))
            for a, b in combinations(azimuth_values, 2)
        )
    depth_range_m = None if not distances else float(max(distances) - min(distances))
    azimuth_coverage_score = float(len(azimuth_bins))
    distance_coverage_score = float(len(distance_bins))
    seam_coverage_score = float(sum(1 for row in per_human if row["near_seam_bool"])) + float(seam_crossing_risk_count)
    scale_coverage_score = float(len(scale_bins))
    spatial_diversity_score = (
        2.0 * len(distance_bins)
        + 1.0 * len(azimuth_bins)
        + 1.0 * len(scale_bins)
        + (1.0 if has_close else 0.0)
        + (1.0 if has_far else 0.0)
        + (1.0 if has_multi_depth else 0.0)
    )
    erp_difficulty_score = (
        sum(1.0 for row in per_human if row["near_seam_bool"])
        + sum(1.0 for row in per_human if row["seam_crossing_risk_bool"])
        + sum(1.0 for row in per_human if row["extreme_close_bool"])
        + (1.0 if has_multi_depth else 0.0)
        + float(occlusion_risk)
    )
    return {
        "camera_proxy_available": True,
        "camera_proxy": camera_proxy,
        "per_human": per_human,
        "min_distance_to_camera_m": None if not distances else float(min(distances)),
        "max_distance_to_camera_m": None if not distances else float(max(distances)),
        "depth_range_m": depth_range_m,
        "distance_bin_coverage": distance_bins,
        "azimuth_bin_coverage": azimuth_bins,
        "scale_bin_coverage": scale_bins,
        "has_close_human": bool(has_close),
        "has_far_human": bool(has_far),
        "has_near_seam_human": bool(has_near_seam),
        "near_seam_human_count": int(sum(1 for row in per_human if row["near_seam_bool"])),
        "seam_crossing_risk_human_count": int(seam_crossing_risk_count),
        "has_multi_depth_humans": bool(has_multi_depth),
        "min_pairwise_azimuth_separation_deg": min_pairwise_azimuth_sep,
        "azimuth_coverage_score": azimuth_coverage_score,
        "distance_coverage_score": distance_coverage_score,
        "seam_coverage_score": seam_coverage_score,
        "scale_coverage_score": scale_coverage_score,
        "multi_human_occlusion_risk_score": float(occlusion_risk),
        "spatial_diversity_score": float(spatial_diversity_score),
        "erp_difficulty_score": float(erp_difficulty_score),
    }


def _camera_proxy_signature(camera_proxy):
    if not camera_proxy:
        return None
    position_xyz = camera_proxy.get("position_xyz_m") or [0.0, 0.0, 0.0]
    yaw_deg = float(camera_proxy.get("yaw_deg") or 0.0)
    return {
        "position_xyz_m": [float(position_xyz[0]), float(position_xyz[1]), float(position_xyz[2])],
        "yaw_deg": yaw_deg,
        "key": (
            round(float(position_xyz[0]), 3),
            round(float(position_xyz[1]), 3),
            round(float(position_xyz[2]), 3),
            round(yaw_deg, 3),
        ),
    }


def _safe_sorted_profile(values):
    return sorted(value for value in values if value is not None)


def _scene_spatial_dedup_signature(scene):
    spatial = scene.get("spatial_camera") or {}
    per_human = spatial.get("per_human") or []
    humans = scene.get("humans") or []
    by_index = {int(row.get("human_index", -1)): row for row in per_human}
    human_rows = []
    for human_index, human in enumerate(humans):
        spatial_row = by_index.get(int(human_index), {})
        position_xyz = human.get("position_xyz_m") or [0.0, 0.0, 0.0]
        yaw_rad = human.get("yaw_rad")
        yaw_deg = math.degrees(float(yaw_rad)) if yaw_rad is not None else None
        motion_id = _normalize_motion_id(human.get("motion_id"))
        identity_id = _motion_identity(motion_id)
        human_rows.append(
            {
                "human_index": int(human_index),
                "motion_id": motion_id,
                "identity_id": identity_id,
                "spawn_xy_m": [float(position_xyz[0]), float(position_xyz[1])],
                "spawn_xyz_m": [float(position_xyz[0]), float(position_xyz[1]), float(position_xyz[2])],
                "spawn_yaw_deg": None if yaw_deg is None else float(yaw_deg),
                "distance_bin": spatial_row.get("distance_bin"),
                "azimuth_bin": spatial_row.get("azimuth_bin"),
                "seam_bin": spatial_row.get("seam_bin"),
                "scale_bin": spatial_row.get("scale_bin"),
                "distance_to_camera_m": spatial_row.get("distance_to_camera_m"),
                "azimuth_relative_to_camera_deg": spatial_row.get("azimuth_relative_to_camera_deg"),
                "seam_distance_deg": spatial_row.get("seam_distance_deg"),
            }
        )
    camera_signature = _camera_proxy_signature(spatial.get("camera_proxy"))
    return {
        "room": scene.get("room"),
        "human_count": int(scene.get("human_count", len(humans))),
        "camera_proxy": camera_signature,
        "motion_ids": _safe_sorted_profile(row["motion_id"] for row in human_rows),
        "identity_ids": _safe_sorted_profile(row["identity_id"] for row in human_rows),
        "distance_bins": _safe_sorted_profile(row["distance_bin"] for row in human_rows),
        "azimuth_bins": _safe_sorted_profile(row["azimuth_bin"] for row in human_rows),
        "seam_bins": _safe_sorted_profile(row["seam_bin"] for row in human_rows),
        "scale_bins": _safe_sorted_profile(row["scale_bin"] for row in human_rows),
        "humans": human_rows,
    }


def _jaccard_similarity(left_values, right_values):
    left_set = {value for value in left_values if value is not None}
    right_set = {value for value in right_values if value is not None}
    if not left_set and not right_set:
        return 1.0
    union = left_set | right_set
    if not union:
        return 0.0
    return float(len(left_set & right_set) / len(union))


def _profile_exact_match(left_values, right_values):
    return list(left_values) == list(right_values)


def _human_exact_match(left_human, right_human):
    yaw_left = left_human.get("spawn_yaw_deg")
    yaw_right = right_human.get("spawn_yaw_deg")
    return (
        left_human.get("motion_id") == right_human.get("motion_id")
        and left_human.get("identity_id") == right_human.get("identity_id")
        and round(float(left_human["spawn_xy_m"][0]), 3) == round(float(right_human["spawn_xy_m"][0]), 3)
        and round(float(left_human["spawn_xy_m"][1]), 3) == round(float(right_human["spawn_xy_m"][1]), 3)
        and (
            (yaw_left is None and yaw_right is None)
            or (
                yaw_left is not None
                and yaw_right is not None
                and round(float(yaw_left), 3) == round(float(yaw_right), 3)
            )
        )
    )


def _xy_distance_m(left_xy, right_xy):
    dx = float(left_xy[0]) - float(right_xy[0])
    dy = float(left_xy[1]) - float(right_xy[1])
    return float(math.sqrt(dx * dx + dy * dy))


def _yaw_difference_deg(left_yaw, right_yaw):
    if left_yaw is None or right_yaw is None:
        return None
    diff = abs(float(left_yaw) - float(right_yaw)) % 360.0
    return float(min(diff, 360.0 - diff))


def _best_human_matching(left_humans, right_humans):
    if len(left_humans) != len(right_humans):
        return None
    indices = list(range(len(right_humans)))
    best = None
    for perm in permutations(indices):
        pair_rows = []
        total_xy = 0.0
        total_yaw = 0.0
        yaw_count = 0
        exact_same_count = 0
        for left_index, right_index in enumerate(perm):
            left_human = left_humans[left_index]
            right_human = right_humans[right_index]
            xy_distance_m = _xy_distance_m(left_human["spawn_xy_m"], right_human["spawn_xy_m"])
            yaw_diff_deg = _yaw_difference_deg(left_human.get("spawn_yaw_deg"), right_human.get("spawn_yaw_deg"))
            if yaw_diff_deg is not None:
                total_yaw += yaw_diff_deg
                yaw_count += 1
            if _human_exact_match(left_human, right_human):
                exact_same_count += 1
            total_xy += xy_distance_m
            pair_rows.append(
                {
                    "left_human_index": int(left_human["human_index"]),
                    "right_human_index": int(right_human["human_index"]),
                    "left_motion_id": left_human.get("motion_id"),
                    "right_motion_id": right_human.get("motion_id"),
                    "xy_distance_m": float(xy_distance_m),
                    "yaw_difference_deg": yaw_diff_deg,
                    "exact_same_human_motion_spawn_yaw": _human_exact_match(left_human, right_human),
                }
            )
        mean_xy = float(total_xy / len(left_humans)) if left_humans else 0.0
        mean_yaw = None if yaw_count == 0 else float(total_yaw / yaw_count)
        score = (mean_xy, 0 if exact_same_count > 0 else 1, float("inf") if mean_yaw is None else mean_yaw)
        if best is None or score < best["score"]:
            best = {
                "score": score,
                "mean_matched_xy_distance_m": mean_xy,
                "mean_matched_yaw_difference_deg": mean_yaw,
                "exact_same_human_count": int(exact_same_count),
                "pair_rows": pair_rows,
            }
    return best


def _scene_quality_tuple(scene):
    spatial = scene.get("spatial_camera") or {}
    motion_ids = {_normalize_motion_id(human.get("motion_id")) for human in scene.get("humans", [])}
    identity_ids = {_motion_identity(human.get("motion_id")) for human in scene.get("humans", [])}
    return (
        float(spatial.get("erp_difficulty_score") or 0.0),
        float(spatial.get("depth_range_m") or 0.0),
        int(spatial.get("seam_crossing_risk_human_count") or 0),
        len(motion_ids),
        len(identity_ids),
        float(spatial.get("spatial_diversity_score") or 0.0),
        scene.get("miniscene_id") or "",
    )


def _scene_is_spatial_duplicate(left_scene, right_scene, xy_threshold_m):
    left_sig = _scene_spatial_dedup_signature(left_scene)
    right_sig = _scene_spatial_dedup_signature(right_scene)
    same_room = left_sig.get("room") == right_sig.get("room")
    same_human_count = int(left_sig.get("human_count", 0)) == int(right_sig.get("human_count", 0))
    left_camera = (left_sig.get("camera_proxy") or {}).get("key")
    right_camera = (right_sig.get("camera_proxy") or {}).get("key")
    same_camera_proxy = left_camera is not None and left_camera == right_camera
    matching = _best_human_matching(left_sig.get("humans", []), right_sig.get("humans", []))
    mean_xy = None if matching is None else matching["mean_matched_xy_distance_m"]
    same_profiles = (
        _profile_exact_match(left_sig.get("distance_bins", []), right_sig.get("distance_bins", []))
        and _profile_exact_match(left_sig.get("azimuth_bins", []), right_sig.get("azimuth_bins", []))
        and _profile_exact_match(left_sig.get("seam_bins", []), right_sig.get("seam_bins", []))
    )
    exact_same_human = bool(matching and matching.get("exact_same_human_count", 0) > 0)
    is_duplicate = bool(
        same_room
        and same_human_count
        and same_camera_proxy
        and matching is not None
        and mean_xy is not None
        and float(mean_xy) < float(xy_threshold_m)
        and (exact_same_human or same_profiles)
    )
    return {
        "is_duplicate": bool(is_duplicate),
        "same_room": bool(same_room),
        "same_human_count": bool(same_human_count),
        "same_camera_proxy": bool(same_camera_proxy),
        "mean_matched_xy_distance_m": mean_xy,
        "mean_matched_yaw_difference_deg": None if matching is None else matching.get("mean_matched_yaw_difference_deg"),
        "exact_same_human_count": 0 if matching is None else int(matching.get("exact_same_human_count", 0)),
        "pair_rows": [] if matching is None else matching.get("pair_rows", []),
        "motion_jaccard": _jaccard_similarity(left_sig.get("motion_ids", []), right_sig.get("motion_ids", [])),
        "identity_jaccard": _jaccard_similarity(left_sig.get("identity_ids", []), right_sig.get("identity_ids", [])),
        "distance_profile_identical": _profile_exact_match(left_sig.get("distance_bins", []), right_sig.get("distance_bins", [])),
        "azimuth_profile_identical": _profile_exact_match(left_sig.get("azimuth_bins", []), right_sig.get("azimuth_bins", [])),
        "seam_profile_identical": _profile_exact_match(left_sig.get("seam_bins", []), right_sig.get("seam_bins", [])),
        "scale_profile_identical": _profile_exact_match(left_sig.get("scale_bins", []), right_sig.get("scale_bins", [])),
        "left_signature": left_sig,
        "right_signature": right_sig,
    }


def _build_group_scene_candidate(
    metadata,
    room_name,
    group,
    spawn_lookup,
    ordinal,
    frame_start,
    frame_end,
    distance_bins_m,
    near_seam_threshold_deg,
    azimuth_bin_count,
    scale_bin_thresholds_m=DEFAULT_SCALE_BIN_THRESHOLDS_M,
):
    scene = _build_group_miniscene(
        room_name,
        ordinal,
        group,
        spawn_lookup,
        frame_start,
        frame_end,
    )
    scene["spatial_camera"] = _scene_spatial_camera_summary(
        metadata,
        room_name,
        scene.get("humans", []),
        distance_bins_m=distance_bins_m,
        near_seam_threshold_deg=near_seam_threshold_deg,
        azimuth_bin_count=azimuth_bin_count,
        scale_bin_thresholds_m=scale_bin_thresholds_m,
    )
    return scene


def _post_select_spatial_dedup(
    selected_scenes,
    candidate_scenes,
    enable_spatial_dedup=False,
    spatial_dedup_xy_threshold_m=0.4,
    spatial_dedup_report_only=False,
    max_rug_support_reuse=0,
    max_multi_human_per_room=0,
    max_selected_motion_usage_per_manifest=0,
    max_selected_identity_usage_per_manifest=0,
):
    report = {
        "enabled": bool(enable_spatial_dedup),
        "report_only": bool(spatial_dedup_report_only),
        "xy_threshold_m": float(spatial_dedup_xy_threshold_m),
        "scene_count_before": int(len(selected_scenes)),
        "scene_count_after_dedup": int(len(selected_scenes)),
        "scene_count_after_backfill": int(len(selected_scenes)),
        "duplicate_pair_count": 0,
        "duplicate_pairs": [],
        "removed_miniscenes": [],
        "kept_miniscenes": [],
        "backfill_added_miniscenes": [],
        "backfill_skipped_rug_reuse_miniscenes": [],
        "backfill_skipped_room_cap_miniscenes": [],
        "backfill_skipped_motion_cap_miniscenes": [],
        "backfill_skipped_identity_cap_miniscenes": [],
    }
    if not enable_spatial_dedup:
        return list(selected_scenes), report

    active_scenes = list(selected_scenes)
    removed_ids = set()
    duplicate_pairs = []
    for left_index in range(len(selected_scenes)):
        left_scene = selected_scenes[left_index]
        if left_scene.get("miniscene_id") in removed_ids:
            continue
        for right_index in range(left_index + 1, len(selected_scenes)):
            right_scene = selected_scenes[right_index]
            if right_scene.get("miniscene_id") in removed_ids:
                continue
            similarity = _scene_is_spatial_duplicate(
                left_scene,
                right_scene,
                spatial_dedup_xy_threshold_m,
            )
            if not similarity.get("is_duplicate"):
                continue
            left_quality = _scene_quality_tuple(left_scene)
            right_quality = _scene_quality_tuple(right_scene)
            if right_quality > left_quality:
                kept_scene = right_scene
                removed_scene = left_scene
            else:
                kept_scene = left_scene
                removed_scene = right_scene
            removed_ids.add(removed_scene.get("miniscene_id"))
            duplicate_pairs.append(
                {
                    "left_miniscene_id": left_scene.get("miniscene_id"),
                    "right_miniscene_id": right_scene.get("miniscene_id"),
                    "kept_miniscene_id": kept_scene.get("miniscene_id"),
                    "removed_miniscene_id": removed_scene.get("miniscene_id"),
                    "removal_reason": "near_duplicate_spatial_signature",
                    "kept_quality_tuple": list(left_quality if kept_scene is left_scene else right_quality),
                    "removed_quality_tuple": list(right_quality if removed_scene is right_scene else left_quality),
                    **similarity,
                }
            )
    deduped_scenes = [
        scene
        for scene in selected_scenes
        if scene.get("miniscene_id") not in removed_ids
    ]
    report["duplicate_pair_count"] = int(len(duplicate_pairs))
    report["duplicate_pairs"] = duplicate_pairs
    report["removed_miniscenes"] = sorted(removed_ids)
    report["kept_miniscenes"] = sorted(scene.get("miniscene_id") for scene in deduped_scenes)
    report["scene_count_after_dedup"] = int(len(deduped_scenes))
    if spatial_dedup_report_only:
        return list(selected_scenes), report

    target_count = len(selected_scenes)
    selected_ids = {scene.get("miniscene_id") for scene in deduped_scenes}
    room_counts = Counter(scene.get("room") for scene in deduped_scenes)
    motion_counts = Counter(
        _normalize_motion_id(human.get("motion_id"))
        for scene in deduped_scenes
        for human in scene.get("humans", [])
    )
    identity_counts = Counter(
        _motion_identity(human.get("motion_id"))
        for scene in deduped_scenes
        for human in scene.get("humans", [])
    )
    for candidate in sorted(candidate_scenes, key=_scene_quality_tuple, reverse=True):
        if len(deduped_scenes) >= target_count:
            break
        candidate_id = candidate.get("miniscene_id")
        if candidate_id in selected_ids:
            continue
        candidate_room = candidate.get("room")
        if (
            int(max_multi_human_per_room or 0) > 0
            and room_counts[candidate_room] >= int(max_multi_human_per_room)
        ):
            report["backfill_skipped_room_cap_miniscenes"].append(candidate_id)
            continue
        candidate_motion_counts = Counter(
            _normalize_motion_id(human.get("motion_id"))
            for human in candidate.get("humans", [])
        )
        candidate_identity_counts = Counter(
            _motion_identity(human.get("motion_id"))
            for human in candidate.get("humans", [])
        )
        if int(max_selected_motion_usage_per_manifest or 0) > 0 and any(
            motion_counts[motion_id] + count > int(max_selected_motion_usage_per_manifest)
            for motion_id, count in candidate_motion_counts.items()
        ):
            report["backfill_skipped_motion_cap_miniscenes"].append(candidate_id)
            continue
        if int(max_selected_identity_usage_per_manifest or 0) > 0 and any(
            identity_counts[identity_id] + count > int(max_selected_identity_usage_per_manifest)
            for identity_id, count in candidate_identity_counts.items()
        ):
            report["backfill_skipped_identity_cap_miniscenes"].append(candidate_id)
            continue
        if int(max_rug_support_reuse or 0) > 0:
            selected_rug_counts = Counter(
                signature
                for scene in deduped_scenes
                for signature in _rug_support_signatures_from_humans(scene.get("humans", []))
            )
            candidate_rug_signatures = _rug_support_signatures_from_humans(
                candidate.get("humans", [])
            )
            if any(
                selected_rug_counts[signature] >= int(max_rug_support_reuse)
                for signature in candidate_rug_signatures
            ):
                report["backfill_skipped_rug_reuse_miniscenes"].append(candidate_id)
                continue
        duplicate = False
        for existing in deduped_scenes:
            similarity = _scene_is_spatial_duplicate(
                candidate,
                existing,
                spatial_dedup_xy_threshold_m,
            )
            if similarity.get("is_duplicate"):
                duplicate = True
                break
        if duplicate:
            continue
        deduped_scenes.append(candidate)
        selected_ids.add(candidate_id)
        room_counts[candidate_room] += 1
        motion_counts.update(candidate_motion_counts)
        identity_counts.update(candidate_identity_counts)
        report["backfill_added_miniscenes"].append(candidate_id)
    report["scene_count_after_backfill"] = int(len(deduped_scenes))
    return deduped_scenes, report


def _spatial_camera_audit_report(
    metadata,
    valid_single_by_room,
    final_manifest,
    distance_bins_m,
    near_seam_threshold_deg=20.0,
    azimuth_bin_count=DEFAULT_AZIMUTH_BIN_COUNT,
    scale_bin_thresholds_m=DEFAULT_SCALE_BIN_THRESHOLDS_M,
):
    valid_single_rows = []
    distance_bin_counts = Counter()
    azimuth_bin_counts = Counter()
    azimuth_bin_8_counts = Counter()
    azimuth_bin_12_counts = Counter()
    seam_bucket_counts = Counter()
    scale_bin_counts = Counter()
    close_count = 0
    far_count = 0
    near_seam_human_count = 0
    seam_crossing_risk_human_count = 0
    all_humans = []
    per_room_spatial_coverage = defaultdict(lambda: {
        "distance_bins": set(),
        "azimuth_bins": set(),
        "scale_bins": set(),
        "scene_count": 0,
    })
    for room_name, rows in valid_single_by_room.items():
        for row in rows:
            spawn_pose = row.get("spawn_pose") or {}
            summary = _scene_spatial_camera_summary(
                metadata,
                room_name,
                [
                    {
                        "motion_id": row.get("motion_id"),
                        "position_xyz_m": spawn_pose.get("position_xyz"),
                    }
                ],
                distance_bins_m=distance_bins_m,
                near_seam_threshold_deg=near_seam_threshold_deg,
                azimuth_bin_count=azimuth_bin_count,
                scale_bin_thresholds_m=scale_bin_thresholds_m,
            )
            valid_single_rows.append(
                {
                    "room": room_name,
                    "spawn_index": row.get("spawn_index"),
                    "motion_id": row.get("motion_id"),
                    "spatial_camera": summary,
                }
            )
    final_scene_rows = []
    for scene in final_manifest.get("miniscenes", []):
        summary = _scene_spatial_camera_summary(
            metadata,
            scene.get("room"),
            scene.get("humans", []),
            distance_bins_m=distance_bins_m,
            near_seam_threshold_deg=near_seam_threshold_deg,
            azimuth_bin_count=azimuth_bin_count,
            scale_bin_thresholds_m=scale_bin_thresholds_m,
        )
        final_scene_rows.append(
            {
                "miniscene_id": scene.get("miniscene_id"),
                "room": scene.get("room"),
                "human_count": int(scene.get("human_count", len(scene.get("humans", [])))),
                "spatial_camera": summary,
            }
        )
        for human in summary.get("per_human", []):
            distance_bin_counts[human["distance_bin"]] += 1
            azimuth_bin_counts[human["azimuth_bin"]] += 1
            azimuth_bin_8_counts[human["azimuth_bin_8"]] += 1
            azimuth_bin_12_counts[human["azimuth_bin_12"]] += 1
            seam_bucket_counts[human["seam_bin"]] += 1
            scale_bin_counts[human["scale_bin"]] += 1
            close_count += int(bool(human["close_camera_bool"]))
            far_count += int(bool(human["far_camera_bool"]))
            near_seam_human_count += int(bool(human["near_seam_bool"]))
            seam_crossing_risk_human_count += int(bool(human["seam_crossing_risk_bool"]))
            per_room_spatial_coverage[scene.get("room")]["distance_bins"].add(human["distance_bin"])
            per_room_spatial_coverage[scene.get("room")]["azimuth_bins"].add(human["azimuth_bin"])
            per_room_spatial_coverage[scene.get("room")]["scale_bins"].add(human["scale_bin"])
            all_humans.append(
                {
                    "miniscene_id": scene.get("miniscene_id"),
                    "room": scene.get("room"),
                    **human,
                }
            )
        per_room_spatial_coverage[scene.get("room")]["scene_count"] += 1
    all_humans_sorted_by_distance = sorted(all_humans, key=lambda row: float(row["distance_to_camera_m"]))
    all_humans_sorted_by_seam = sorted(all_humans, key=lambda row: float(row["seam_distance_deg"]))
    return {
        "camera_proxy_policy": "room_representative_point",
        "distance_bins_m": list(distance_bins_m),
        "near_seam_threshold_deg": float(near_seam_threshold_deg),
        "azimuth_bin_count": int(azimuth_bin_count),
        "scale_bin_thresholds_m": list(scale_bin_thresholds_m),
        "valid_single_candidate_rows": valid_single_rows,
        "final_miniscene_rows": final_scene_rows,
        "summary_histograms": {
            "distance_bins": dict(sorted(distance_bin_counts.items())),
            "azimuth_bins": dict(sorted(azimuth_bin_counts.items())),
            "azimuth_bins_8": dict(sorted(azimuth_bin_8_counts.items())),
            "azimuth_bins_12": dict(sorted(azimuth_bin_12_counts.items())),
            "seam_bins": dict(sorted(seam_bucket_counts.items())),
            "scale_proxy_bins": dict(sorted(scale_bin_counts.items())),
            "close_human_count": int(close_count),
            "far_human_count": int(far_count),
            "near_seam_human_count": int(near_seam_human_count),
            "seam_crossing_risk_human_count": int(seam_crossing_risk_human_count),
            "scenes_with_near_seam_human": int(
                sum(1 for row in final_scene_rows if row["spatial_camera"].get("has_near_seam_human"))
            ),
            "scenes_with_seam_crossing_risk": int(
                sum(1 for row in final_scene_rows if row["spatial_camera"].get("seam_crossing_risk_human_count", 0) > 0)
            ),
            "per_room_spatial_coverage": {
                room: {
                    "scene_count": int(payload["scene_count"]),
                    "distance_bins": sorted(payload["distance_bins"]),
                    "azimuth_bins": sorted(payload["azimuth_bins"]),
                    "scale_bins": sorted(payload["scale_bins"]),
                }
                for room, payload in sorted(per_room_spatial_coverage.items())
            },
            "distance_histogram_0p5m": dict(
                sorted(
                    Counter(
                        f"[{math.floor(float(row['distance_to_camera_m'])/0.5)*0.5:.1f},{math.floor(float(row['distance_to_camera_m'])/0.5)*0.5+0.5:.1f})"
                        for row in all_humans
                    ).items(),
                    key=lambda kv: float(kv[0].split(',')[0][1:]),
                )
            ),
            "top_10_closest_humans": all_humans_sorted_by_distance[:10],
            "top_10_farthest_humans": list(reversed(all_humans_sorted_by_distance[-10:])),
            "top_10_closest_to_seam_humans": all_humans_sorted_by_seam[:10],
        },
    }


def _build_augmented_metadata(
    metadata,
    spawn_yaw_sweep_deg,
    extra_free_space_spawn_samples=0,
    free_space_sampling_seed=0,
    min_spawn_wall_clearance_m=MIN_HUMAN_WALL_CLEARANCE_M,
    min_spawn_obstacle_clearance_m=MIN_HUMAN_OBSTACLE_CLEARANCE_M,
    enable_rug_spawn_surfaces=False,
    rug_spawn_samples_per_surface=1,
    rug_support_margin_m=CAPSULE_RADIUS_M,
    add_center_facing_yaws=False,
    bedlam_forward_yaw_offset_deg=0.0,
):
    augmented = copy.deepcopy(metadata)
    original_spawn_poses = list(augmented.get("spawn_poses", []))
    room_template_spawns = defaultdict(list)
    for index, spawn_pose in enumerate(original_spawn_poses):
        room_template_spawns[str(spawn_pose.get("room"))].append((index, spawn_pose))

    extra_spawn_poses = []
    rug_spawn_poses = []
    rejected_extra_samples = Counter()
    rejected_rug_samples = Counter()
    extra_sample_rows = []
    rug_sample_rows = []
    safe_core_by_room = {}
    selected_free_space_min_distance_by_room = {}
    rng = random.Random(int(free_space_sampling_seed))
    extra_free_space_spawn_samples = max(0, int(extra_free_space_spawn_samples))
    if extra_free_space_spawn_samples > 0:
        for room_record in augmented.get("rooms", []):
            room_name = str(room_record.get("name"))
            room_polygon_points = _xy_polygon_points(room_record, "floor_polygon_world_xy")
            if len(room_polygon_points) < 3:
                continue
            safe_core_xy, safe_core_report = _room_safe_core_xy(
                augmented,
                room_record,
                seed=free_space_sampling_seed,
            )
            safe_core_by_room[room_name] = safe_core_report
            room_obstacles = _find_room_obstacles(augmented, room_name)
            min_x = min(point[0] for point in room_polygon_points)
            max_x = max(point[0] for point in room_polygon_points)
            min_y = min(point[1] for point in room_polygon_points)
            max_y = max(point[1] for point in room_polygon_points)
            attempts = 0
            candidates = []
            max_attempts = max(100, int(extra_free_space_spawn_samples) * 40)
            templates = room_template_spawns.get(room_name, [])
            while attempts < max_attempts:
                attempts += 1
                point_xy = (
                    float(rng.uniform(min_x, max_x)),
                    float(rng.uniform(min_y, max_y)),
                )
                if not _point_in_polygon_xy(point_xy, room_polygon_points):
                    rejected_extra_samples["outside_room_polygon"] += 1
                    continue
                wall_clearance = _point_polygon_clearance_xy(point_xy, room_polygon_points, radius_m=0.0)
                if wall_clearance is None or wall_clearance < float(min_spawn_wall_clearance_m):
                    rejected_extra_samples["wall_clearance"] += 1
                    continue
                obstacle_clearance = _point_clearance_to_obstacles_m(room_obstacles, point_xy)
                if (
                    obstacle_clearance is not None
                    and obstacle_clearance < float(min_spawn_obstacle_clearance_m)
                ):
                    rejected_extra_samples["obstacle_clearance"] += 1
                    continue
                safe_clearance = min(
                    float(wall_clearance),
                    float("inf") if obstacle_clearance is None else float(obstacle_clearance),
                )
                safe_core_distance = (
                    0.0
                    if safe_core_xy is None
                    else float(math.hypot(point_xy[0] - safe_core_xy[0], point_xy[1] - safe_core_xy[1]))
                )
                candidates.append(
                    {
                        "point_xy": point_xy,
                        "wall_clearance_m": wall_clearance,
                        "obstacle_clearance_m": obstacle_clearance,
                        "safe_clearance_m": safe_clearance,
                        "safe_core_distance_m": safe_core_distance,
                        "score": float(safe_clearance) - 0.05 * safe_core_distance,
                    }
                )
            candidates.sort(
                key=lambda row: (
                    -float(row["score"]),
                    -float(row["safe_clearance_m"]),
                    float(row["safe_core_distance_m"]),
                )
            )
            # Keep the high-clearance seed, then spread the remaining samples
            # over the valid region. Taking the top-N clearance candidates
            # concentrates every spawn around the same room safe core.
            selected_candidates = []
            remaining_candidates = list(candidates)
            if remaining_candidates and extra_free_space_spawn_samples > 0:
                selected_candidates.append(remaining_candidates.pop(0))
            while remaining_candidates and len(selected_candidates) < extra_free_space_spawn_samples:
                best_index = max(
                    range(len(remaining_candidates)),
                    key=lambda index: (
                        min(
                            math.hypot(
                                remaining_candidates[index]["point_xy"][0] - selected["point_xy"][0],
                                remaining_candidates[index]["point_xy"][1] - selected["point_xy"][1],
                            )
                            for selected in selected_candidates
                        ),
                        float(remaining_candidates[index]["score"]),
                        float(remaining_candidates[index]["safe_clearance_m"]),
                    ),
                )
                selected_candidates.append(remaining_candidates.pop(best_index))
            if len(selected_candidates) > 1:
                selected_free_space_min_distance_by_room[room_name] = min(
                    math.hypot(
                        left["point_xy"][0] - right["point_xy"][0],
                        left["point_xy"][1] - right["point_xy"][1],
                    )
                    for left_index, left in enumerate(selected_candidates)
                    for right in selected_candidates[left_index + 1:]
                )
            else:
                selected_free_space_min_distance_by_room[room_name] = None

            accepted = 0
            for candidate in selected_candidates:
                point_xy = candidate["point_xy"]
                wall_clearance = candidate["wall_clearance_m"]
                obstacle_clearance = candidate["obstacle_clearance_m"]
                if templates:
                    template_index, template_spawn = templates[accepted % len(templates)]
                    spawn_yaw = float(template_spawn.get("yaw") or 0.0)
                    pose_type = template_spawn.get("pose_type")
                    activity_hint = template_spawn.get("activity_hint")
                    target_object = template_spawn.get("target_object")
                else:
                    template_index = None
                    template_spawn = {}
                    spawn_yaw = 0.0
                    pose_type = "free_space_augmented"
                    activity_hint = None
                    target_object = None
                position_z = float(room_record.get("floor_z") or 0.0)
                row = {
                    "room": room_name,
                    "position_xyz": [float(point_xy[0]), float(point_xy[1]), position_z],
                    "yaw": spawn_yaw,
                    "target_object": target_object,
                    "activity_hint": activity_hint,
                    "pose_type": pose_type,
                    "source": "free_space_augmented",
                    "augmentation": {
                        "type": "free_space_spawn",
                        "template_spawn_index": template_index,
                        "wall_clearance_m": wall_clearance,
                        "obstacle_clearance_m": obstacle_clearance,
                        "safe_clearance_m": candidate["safe_clearance_m"],
                        "safe_core_distance_m": candidate["safe_core_distance_m"],
                    },
                }
                extra_spawn_poses.append(row)
                extra_sample_rows.append(
                    {
                        "room": room_name,
                        "position_xy": [float(point_xy[0]), float(point_xy[1])],
                        "yaw": float(spawn_yaw),
                        "wall_clearance_m": wall_clearance,
                        "obstacle_clearance_m": obstacle_clearance,
                        "safe_clearance_m": candidate["safe_clearance_m"],
                        "safe_core_distance_m": candidate["safe_core_distance_m"],
                        "template_spawn_index": template_index,
                    }
                )
                accepted += 1
            rejected_extra_samples[f"{room_name}__attempts"] += attempts
            rejected_extra_samples[f"{room_name}__accepted"] += accepted
            rejected_extra_samples[f"{room_name}__valid_candidate_pool"] += len(candidates)

    if bool(enable_rug_spawn_surfaces):
        rug_sample_count = max(1, int(rug_spawn_samples_per_surface or 1))
        for obstacle in augmented.get("obstacles", []):
            if not _is_rug_obstacle(obstacle):
                continue
            support = _rug_support_surface_row(obstacle, rug_support_margin_m)
            if support is None:
                rejected_rug_samples["missing_polygon"] += 1
                continue
            polygon_points = _xy_polygon_points(support, "footprint_world_xy")
            min_x = min(point[0] for point in polygon_points)
            max_x = max(point[0] for point in polygon_points)
            min_y = min(point[1] for point in polygon_points)
            max_y = max(point[1] for point in polygon_points)
            candidates = [
                ((min_x + max_x) * 0.5, (min_y + max_y) * 0.5),
            ]
            attempts = 0
            while len(candidates) < rug_sample_count and attempts < rug_sample_count * 60:
                attempts += 1
                candidates.append(
                    (
                        float(rng.uniform(min_x, max_x)),
                        float(rng.uniform(min_y, max_y)),
                    )
                )
            accepted = 0
            for point_xy in candidates:
                if accepted >= rug_sample_count:
                    break
                clearance_m = _point_polygon_clearance_xy(
                    point_xy,
                    polygon_points,
                    radius_m=float(rug_support_margin_m),
                )
                if clearance_m is None or clearance_m < 0.0:
                    rejected_rug_samples["support_margin_clearance"] += 1
                    continue
                position_z = float(support.get("z_max") or support.get("z_min") or 0.0)
                row = {
                    "room": obstacle.get("room"),
                    "position_xyz": [float(point_xy[0]), float(point_xy[1]), position_z],
                    "yaw": 0.0,
                    "target_object": obstacle.get("object_name"),
                    "activity_hint": "standing_on_rug",
                    "pose_type": "standing",
                    "source": "rug_surface_augmented",
                    "support_surface": support,
                    "augmentation": {
                        "type": "rug_surface_spawn",
                        "support_object_name": obstacle.get("object_name"),
                        "support_clearance_m": float(clearance_m),
                    },
                }
                rug_spawn_poses.append(row)
                rug_sample_rows.append(
                    {
                        "room": obstacle.get("room"),
                        "support_object_name": obstacle.get("object_name"),
                        "position_xy": [float(point_xy[0]), float(point_xy[1])],
                        "position_z": position_z,
                        "support_clearance_m": float(clearance_m),
                    }
                )
                accepted += 1
            rejected_rug_samples[f"{obstacle.get('object_name')}__accepted"] += accepted

    base_spawn_poses = list(original_spawn_poses) + list(extra_spawn_poses) + list(rug_spawn_poses)
    yaw_offsets_deg = _parse_spawn_yaw_sweep_deg(spawn_yaw_sweep_deg)
    augmented_spawn_poses = []
    yaw_augmented_rows = []
    for base_index, spawn_pose in enumerate(base_spawn_poses):
        base_yaw = float(spawn_pose.get("yaw") or 0.0)
        yaw_values = [(float(yaw_offset_deg), float(base_yaw + math.radians(float(yaw_offset_deg))), "yaw_sweep") for yaw_offset_deg in yaw_offsets_deg]
        if bool(add_center_facing_yaws):
            room_record = _find_room(augmented, spawn_pose.get("room"))
            room_name = str(spawn_pose.get("room"))
            center_xy = None
            if room_record is not None:
                safe_core_report = safe_core_by_room.get(room_name)
                if safe_core_report and safe_core_report.get("xy"):
                    center_xy = (
                        float(safe_core_report["xy"][0]),
                        float(safe_core_report["xy"][1]),
                    )
                else:
                    center_xy, safe_core_report = _room_safe_core_xy(
                        augmented,
                        room_record,
                        seed=free_space_sampling_seed,
                    )
                    safe_core_by_room.setdefault(room_name, safe_core_report)
            if center_xy is None and room_record is not None:
                center_xy = _room_metadata_centroid_xy(room_record)
            position = spawn_pose.get("position_xyz") or []
            if center_xy is not None and len(position) >= 2:
                center_yaw_rad = math.atan2(float(center_xy[1]) - float(position[1]), float(center_xy[0]) - float(position[0]))
                center_yaw_rad += math.radians(float(bedlam_forward_yaw_offset_deg))
                for offset_deg in (0.0, -25.0, 25.0):
                    yaw_values.append((float(offset_deg), float(center_yaw_rad + math.radians(offset_deg)), "center_facing_yaw"))
        deduped_yaw_values = []
        seen_yaw_bins = set()
        for yaw_offset_deg, final_yaw_rad, source_type in yaw_values:
            yaw_bin = int(round((math.degrees(float(final_yaw_rad)) % 360.0) / 5.0))
            if yaw_bin in seen_yaw_bins:
                continue
            seen_yaw_bins.add(yaw_bin)
            deduped_yaw_values.append((yaw_offset_deg, final_yaw_rad, source_type))
        for yaw_offset_deg, final_yaw_rad, source_type in deduped_yaw_values:
            if abs(float(yaw_offset_deg)) < 1e-9:
                new_spawn = copy.deepcopy(spawn_pose)
                new_spawn["yaw"] = float(final_yaw_rad)
            else:
                new_spawn = copy.deepcopy(spawn_pose)
                new_spawn["yaw"] = float(final_yaw_rad)
            augmentation = dict(new_spawn.get("augmentation") or {})
            augmentation.update(
                {
                    "type": str(source_type),
                    "base_spawn_index": int(base_index),
                    "yaw_offset_deg": float(yaw_offset_deg),
                }
            )
            new_spawn["augmentation"] = augmentation
            augmented_spawn_poses.append(new_spawn)
            yaw_augmented_rows.append(
                {
                    "base_spawn_index": int(base_index),
                    "room": new_spawn.get("room"),
                    "base_yaw_rad": base_yaw,
                    "yaw_offset_deg": float(yaw_offset_deg),
                    "final_yaw_rad": float(new_spawn.get("yaw") or 0.0),
                    "source": new_spawn.get("source"),
                    "yaw_source_type": str(source_type),
                }
            )
    augmented["spawn_poses"] = augmented_spawn_poses
    report = {
        "original_spawn_pose_count": len(original_spawn_poses),
        "extra_free_space_spawn_samples_requested": int(extra_free_space_spawn_samples),
        "extra_free_space_spawn_samples_generated": len(extra_spawn_poses),
        "free_space_sampling_strategy": "highest_clearance_seed_then_farthest_point",
        "selected_free_space_min_distance_by_room": selected_free_space_min_distance_by_room,
        "rug_spawn_surfaces_enabled": bool(enable_rug_spawn_surfaces),
        "rug_spawn_samples_per_surface": int(rug_spawn_samples_per_surface),
        "rug_support_margin_m": float(rug_support_margin_m),
        "rug_spawn_pose_count": len(rug_spawn_poses),
        "base_spawn_pose_count_before_yaw_sweep": len(base_spawn_poses),
        "yaw_offsets_deg": [float(item) for item in yaw_offsets_deg],
        "add_center_facing_yaws": bool(add_center_facing_yaws),
        "augmented_spawn_pose_count": len(augmented_spawn_poses),
        "free_space_sampling_seed": int(free_space_sampling_seed),
        "min_spawn_wall_clearance_m": float(min_spawn_wall_clearance_m),
        "min_spawn_obstacle_clearance_m": float(min_spawn_obstacle_clearance_m),
        "extra_sample_rejection_counts": dict(sorted(rejected_extra_samples.items())),
        "rug_sample_rejection_counts": dict(sorted(rejected_rug_samples.items())),
        "safe_core_by_room": safe_core_by_room,
        "extra_sample_rows": extra_sample_rows,
        "rug_sample_rows": rug_sample_rows,
        "yaw_augmented_rows": yaw_augmented_rows[:200],
    }
    return augmented, report


def _ordered_spawn_indices_for_motion(
    metadata,
    motion_id,
    placement_search_seed=0,
    spawn_yaw_prior_mode="room_center",
    spawn_yaw_near_wall_m=1.0,
    spawn_yaw_prior_top_k_per_room=12,
    bedlam_forward_yaw_offset_deg=0.0,
):
    grouped = defaultdict(list)
    for spawn_index, spawn_pose in enumerate(metadata.get("spawn_poses", [])):
        grouped[str(spawn_pose.get("room"))].append(int(spawn_index))
    room_names = sorted(grouped.keys())
    ordered = []
    rng = random.Random(f"{int(placement_search_seed)}::{motion_id}")
    for room_name in room_names:
        room_indices = list(grouped[room_name])
        rng.shuffle(room_indices)
        if str(spawn_yaw_prior_mode or "none").strip().lower() not in ("none", "off", "disabled"):
            ranked_indices = sorted(
                room_indices,
                key=lambda spawn_index: (
                    -_spawn_yaw_priority_score(
                        metadata,
                        metadata["spawn_poses"][spawn_index],
                        mode=spawn_yaw_prior_mode,
                        near_wall_m=spawn_yaw_near_wall_m,
                        bedlam_forward_yaw_offset_deg=bedlam_forward_yaw_offset_deg,
                    )[0],
                    spawn_index,
                ),
            )
            top_k = max(0, int(spawn_yaw_prior_top_k_per_room or 0))
            priority_indices = ranked_indices[:top_k]
            priority_set = set(priority_indices)
            # Keep the pre-existing randomized order for the long tail so the prior cannot starve rooms/yaws.
            room_indices = list(priority_indices) + [index for index in room_indices if index not in priority_set]
        grouped[room_name] = room_indices
    max_len = max((len(indices) for indices in grouped.values()), default=0)
    for i in range(max_len):
        for room_name in room_names:
            room_indices = grouped[room_name]
            if i < len(room_indices):
                ordered.append(room_indices[i])
    return ordered


def _categorize_rejection_reason(reason):
    text = str(reason or "").lower()
    if "no usable floor polygon" in text or "could not find room" in text:
        return "missing_metadata"
    if "room erosion" in text or "exits room polygon" in text:
        return "room_feasibility"
    if "intersects obstacles" in text:
        return "collision"
    return "other"


def _candidate_generation_diagnostics(
    motion_set_report,
    resolved_motion_root_report,
    motion_payloads,
    all_results,
    valid_by_room,
    valid_groups_by_room,
    scene_collision_filter_report,
    npz_root,
):
    allowed_motion_ids = set(motion_set_report.get("motion_ids") or [])
    selected_motion_ids = [_normalize_motion_id(motion_id) for motion_id in resolved_motion_root_report.get("selected_motion_ids", [])]
    selected_motion_id_set = set(selected_motion_ids)
    valid_single_motion_counts = Counter()
    valid_multi_motion_counts = Counter()
    results_by_motion = defaultdict(list)
    reasons_by_motion = defaultdict(Counter)
    category_counts_by_motion = defaultdict(Counter)
    valid_rooms_by_motion = defaultdict(set)
    tested_spawn_count_by_motion = Counter()
    scene_collision_rejection_by_motion = Counter()
    path_metrics_by_motion = {}
    for motion_root_path, payload in motion_payloads:
        motion_id = _normalize_motion_id(_motion_id_from_payload(payload, fallback_path=motion_root_path))
        path_metrics_by_motion[motion_id] = _motion_path_metrics_from_payload(payload)

    for rows in valid_by_room.values():
        for row in rows:
            valid_single_motion_counts[_normalize_motion_id(row.get("motion_id"))] += 1

    for groups in valid_groups_by_room.values():
        for group in groups:
            for human in group.get("humans", []):
                valid_multi_motion_counts[_normalize_motion_id(human.get("motion_id"))] += 1

    for row in all_results:
        motion_id = _normalize_motion_id(row.get("motion_id"))
        results_by_motion[motion_id].append(row)
        tested_spawn_count_by_motion[motion_id] += 1
        if bool((row.get("human_scene_collision_audit") or {}).get("human_scene_collision_detected", False)):
            scene_collision_rejection_by_motion[motion_id] += 1
        for reason in row.get("reasons", []):
            reasons_by_motion[motion_id][str(reason)] += 1
            category_counts_by_motion[motion_id][_categorize_rejection_reason(reason)] += 1
        if row.get("pass"):
            valid_rooms_by_motion[motion_id].add(row.get("room"))

    all_motion_ids = sorted(allowed_motion_ids | selected_motion_id_set | set(results_by_motion.keys()))
    diagnostics_rows = []
    rejection_reason_counts = Counter()
    bottleneck_counts = Counter()
    accepted_path_lengths = []
    rejected_path_lengths = []
    accepted_path_bins = Counter()
    rejected_path_bins = Counter()
    for motion_id in all_motion_ids:
        identity = _motion_identity(motion_id)
        npz_path = Path(npz_root) / f"{motion_id}.npz"
        tested_rows = results_by_motion.get(motion_id, [])
        tested = bool(tested_rows)
        valid_single_pairs = int(valid_single_motion_counts.get(motion_id, 0))
        valid_multi_groups = int(valid_multi_motion_counts.get(motion_id, 0))
        category_counts = category_counts_by_motion.get(motion_id, Counter())
        reason_counts = reasons_by_motion.get(motion_id, Counter())
        has_valid = valid_single_pairs > 0
        rejected_by_collision = bool(tested and not has_valid and category_counts.get("collision", 0) > 0)
        rejected_by_room_feasibility = bool(
            tested and not has_valid and category_counts.get("room_feasibility", 0) > 0
        )
        rejected_by_missing_metadata = bool(
            (not npz_path.is_file()) or (tested and not has_valid and category_counts.get("missing_metadata", 0) > 0)
        )
        path_metrics = path_metrics_by_motion.get(motion_id) or {
            "path_length_m": None,
            "max_displacement_from_start_m": None,
        }
        path_length_m = path_metrics.get("path_length_m")
        if tested and not has_valid:
            if rejected_by_collision:
                bottleneck_counts["collision_rejection"] += 1
            elif rejected_by_room_feasibility:
                bottleneck_counts["room_feasibility_rejection"] += 1
            elif rejected_by_missing_metadata:
                bottleneck_counts["missing_metadata"] += 1
            else:
                bottleneck_counts["other_rejection"] += 1
        elif not tested:
            bottleneck_counts["not_tested"] += 1
        if path_length_m is not None:
            if has_valid:
                accepted_path_lengths.append(path_length_m)
                accepted_path_bins[_path_length_bin_label(path_length_m)] += 1
            elif tested:
                rejected_path_lengths.append(path_length_m)
                rejected_path_bins[_path_length_bin_label(path_length_m)] += 1
        for reason, count in reason_counts.items():
            rejection_reason_counts[reason] += int(count)
        diagnostics_rows.append(
            {
                "motion_id": motion_id,
                "identity": identity,
                "root_trajectory_available": bool(npz_path.is_file()),
                "geometry_cache_renderable": motion_id in allowed_motion_ids if allowed_motion_ids else None,
                "tested_in_collision_planner": tested,
                "tested_spawn_pair_count": int(tested_spawn_count_by_motion.get(motion_id, 0)),
                "valid_single_pair_count": valid_single_pairs,
                "valid_multi_human_group_memberships": valid_multi_groups,
                "valid_room_count": len(valid_rooms_by_motion.get(motion_id, set())),
                "rejected_by_scene_collision": int(scene_collision_rejection_by_motion.get(motion_id, 0)),
                "rejected_by_collision": rejected_by_collision,
                "rejected_by_room_feasibility": rejected_by_room_feasibility,
                "rejected_by_missing_metadata": rejected_by_missing_metadata,
                "path_length_m": path_length_m,
                "max_displacement_from_start_m": path_metrics.get("max_displacement_from_start_m"),
                "rejection_reason_counts": dict(sorted(reason_counts.items())),
            }
        )

    return {
        "motion_set_mode": motion_set_report.get("motion_set_mode"),
        "motion_whitelist_id_count": len(allowed_motion_ids) if allowed_motion_ids else None,
        "resolved_motion_root_report": resolved_motion_root_report,
        "total_motion_ids_considered": len(all_motion_ids),
        "tested_motion_id_count": sum(1 for row in diagnostics_rows if row["tested_in_collision_planner"]),
        "valid_single_motion_id_count": sum(1 for row in diagnostics_rows if row["valid_single_pair_count"] > 0),
        "valid_multi_motion_id_count": sum(
            1 for row in diagnostics_rows if row["valid_multi_human_group_memberships"] > 0
        ),
        "unique_identities_in_valid_single_pairs": len(
            {_motion_identity(motion_id) for motion_id, count in valid_single_motion_counts.items() if count > 0}
        ),
        "unique_identities_in_valid_multi_groups": len(
            {_motion_identity(motion_id) for motion_id, count in valid_multi_motion_counts.items() if count > 0}
        ),
        "aggregate_rejection_reason_counts": dict(sorted(rejection_reason_counts.items())),
        "aggregate_bottleneck_counts": dict(sorted(bottleneck_counts.items())),
        "accepted_motion_path_length_distribution": _distribution_summary(accepted_path_lengths),
        "rejected_motion_path_length_distribution": _distribution_summary(rejected_path_lengths),
        "accepted_motion_path_length_bins": dict(sorted(accepted_path_bins.items())),
        "rejected_motion_path_length_bins": dict(sorted(rejected_path_bins.items())),
        "scene_collision_filter_report": scene_collision_filter_report,
        "motions": diagnostics_rows,
    }


def _motion_set_manifest_filter_report(
    metadata,
    motion_set_report,
    prefilter_manifest,
    valid_single_before,
    valid_single_after,
    valid_two_before,
    valid_two_after,
    manifest,
    scene_collision_filter_report=None,
):
    room_names = sorted(room.get("name") for room in metadata.get("rooms", []))
    per_room = {}
    for room_name in room_names:
        single_before = len(valid_single_before.get(room_name, []))
        single_after = len(valid_single_after.get(room_name, []))
        two_before = len(valid_two_before.get(room_name, []))
        two_after = len(valid_two_after.get(room_name, []))
        per_room[room_name] = {
            "valid_single_pairs_before": single_before,
            "valid_single_pairs_after": single_after,
            "dropped_single_pairs": single_before - single_after,
            "valid_two_human_groups_before": two_before,
            "valid_two_human_groups_after": two_after,
            "dropped_two_human_groups": two_before - two_after,
            "selected_miniscenes_total": int(
                (manifest.get("selected_per_room", {}).get(room_name, {}) or {}).get("total", 0)
            ),
        }

    all_motion_ids_before = sorted(
        {
            _normalize_motion_id(row.get("motion_id"))
            for rows in valid_single_before.values()
            for row in rows
        }
    )
    all_motion_ids_after = sorted(
        {
            _normalize_motion_id(row.get("motion_id"))
            for rows in valid_single_after.values()
            for row in rows
        }
    )
    dropped_motion_ids = sorted(set(all_motion_ids_before) - set(all_motion_ids_after))
    available_motion_distribution = _motion_distribution_from_single_pairs(valid_single_after)
    prefilter_scene_ids = sorted(
        scene.get("miniscene_id") for scene in (prefilter_manifest.get("miniscenes", []) or [])
    )
    kept_scene_ids = sorted(scene.get("miniscene_id") for scene in manifest.get("miniscenes", []))
    dropped_scene_ids = sorted(set(prefilter_scene_ids) - set(kept_scene_ids))

    return {
        "phase": f"{motion_set_report.get('motion_set_mode', 'all')}_manifest_generation",
        "motion_set": motion_set_report,
        "kept_scene_count": len(kept_scene_ids),
        "kept_scene_ids": kept_scene_ids,
        "dropped_scene_count": len(dropped_scene_ids),
        "dropped_scene_ids": dropped_scene_ids,
        "rooms_covered": sorted(
            room_name
            for room_name, row in (manifest.get("selected_per_room", {}) or {}).items()
            if int(row.get("total", 0)) > 0
        ),
        "rooms_without_renderable_miniscenes": list(
            manifest.get("rooms_without_renderable_miniscenes", [])
        ),
        "missing_motion_ids": dropped_motion_ids,
        "available_motion_distribution": available_motion_distribution,
        "scene_collision_filter_report": scene_collision_filter_report,
        "per_room": per_room,
        "summary": {
            "selected_single_human_count": int(manifest.get("selected_single_human_count", 0)),
            "selected_two_human_count": int(manifest.get("selected_two_human_count", 0)),
            "total_selected_miniscenes": int(manifest.get("total_selected_miniscenes", 0)),
            "valid_single_pairs_before": int(sum(len(v) for v in valid_single_before.values())),
            "valid_single_pairs_after": int(sum(len(v) for v in valid_single_after.values())),
            "valid_two_human_groups_before": int(sum(len(v) for v in valid_two_before.values())),
            "valid_two_human_groups_after": int(sum(len(v) for v in valid_two_after.values())),
            "rejected_by_scene_collision": int(
                (scene_collision_filter_report or {}).get("rejected_by_scene_collision", 0)
            ),
        },
    }


def _trajectory_stats(trajectory_result):
    points_xy = trajectory_result.get("points_xy", [])
    return {
        "point_count": len(points_xy),
        "frame_count": len(trajectory_result.get("transformed_frames", [])),
        "z_band_m": list(trajectory_result.get("z_band_m", [])),
    }


def _single_pair_row(evaluation, spawn_index, motion_root_path):
    spawn_pose = evaluation["spawn_pose"]
    trajectory_result = evaluation["trajectory_result"]
    source_motion = trajectory_result.get("source_motion", {})
    return {
        "room": evaluation["room_name"],
        "spawn_index": int(spawn_index),
        "pair_key": f"{evaluation['room_name']}::{int(spawn_index)}::{str(motion_root_path)}",
        "spawn_pose": _spawn_pose_summary(spawn_index, spawn_pose),
        "motion_id": _motion_id_from_payload(source_motion, fallback_path=motion_root_path),
        "motion_root_path": str(motion_root_path),
        "source_motion": source_motion,
        "pass": bool(trajectory_result["pass"]),
        "reasons": list(trajectory_result["reasons"]),
        "collision_objects": list(trajectory_result.get("collisions", [])),
        "support_surface_stay_on_report": trajectory_result.get("support_surface_stay_on_report"),
        "trajectory_stats": _trajectory_stats(trajectory_result),
    }


def _group_spawn_poses_by_room(metadata):
    grouped = defaultdict(list)
    for spawn_index, spawn_pose in enumerate(metadata.get("spawn_poses", [])):
        grouped[spawn_pose.get("room")].append(_spawn_pose_summary(spawn_index, spawn_pose))
    return dict(grouped)


def _build_single_pair_cache(
    metadata,
    motion_root_paths,
    max_placement_attempts_per_motion=0,
    max_valid_placements_per_motion=0,
    max_valid_placements_per_room=0,
    placement_search_seed=0,
    spawn_yaw_prior_mode="room_center",
    spawn_yaw_near_wall_m=1.0,
    spawn_yaw_prior_top_k_per_room=12,
    bedlam_forward_yaw_offset_deg=0.0,
    interhuman_shape="root_xy",
    smplx_skeleton_cache_dir=None,
    smplx_model_dir=DEFAULT_SMPLX_MODEL_DIR,
    npz_root=DEFAULT_BEDLAM_NPZ_ROOT,
    npz_trans_ground_axes=DEFAULT_NPZ_TRANS_GROUND_AXES,
    smplx_skeleton_batch_size=256,
    proxy_playback=None,
):
    motion_payloads = []
    skeleton_payloads_by_motion_id = {}
    for motion_root_path in motion_root_paths:
        payload = _load_motion_root_json(motion_root_path)
        payload["_proxy_playback"] = dict(proxy_playback or {})
        motion_payloads.append((Path(motion_root_path), payload))
        if str(interhuman_shape) == "smplx_skeleton":
            motion_id = _motion_id_from_payload(payload, fallback_path=motion_root_path)
            skeleton_payloads_by_motion_id[_normalize_motion_id(motion_id)] = (
                _load_or_export_smplx_collision_skeleton(
                    motion_id,
                    smplx_skeleton_cache_dir,
                    npz_root=npz_root,
                    smplx_model_dir=smplx_model_dir,
                    npz_trans_ground_axes=npz_trans_ground_axes,
                    batch_size=smplx_skeleton_batch_size,
                )
            )

    for skeleton in skeleton_payloads_by_motion_id.values():
        skeleton["_proxy_playback"] = dict(proxy_playback or {})
    all_results = []
    valid_by_room = defaultdict(list)
    geometry_cache = {}

    for motion_root_path, payload in motion_payloads:
        motion_id = _motion_id_from_payload(payload, fallback_path=motion_root_path)
        spawn_indices = _ordered_spawn_indices_for_motion(
            metadata,
            motion_id,
            placement_search_seed=placement_search_seed,
            spawn_yaw_prior_mode=spawn_yaw_prior_mode,
            spawn_yaw_near_wall_m=spawn_yaw_near_wall_m,
            spawn_yaw_prior_top_k_per_room=spawn_yaw_prior_top_k_per_room,
            bedlam_forward_yaw_offset_deg=bedlam_forward_yaw_offset_deg,
        )
        attempts_for_motion = 0
        valid_for_motion = 0
        valid_for_room = Counter()
        for spawn_index in spawn_indices:
            if (
                int(max_placement_attempts_per_motion) > 0
                and attempts_for_motion >= int(max_placement_attempts_per_motion)
            ):
                break
            spawn_pose = metadata["spawn_poses"][spawn_index]
            room_name = str(spawn_pose.get("room"))
            if (
                int(max_valid_placements_per_room) > 0
                and valid_for_room[room_name] >= int(max_valid_placements_per_room)
            ):
                continue
            if (
                int(max_valid_placements_per_motion) > 0
                and valid_for_motion >= int(max_valid_placements_per_motion)
            ):
                break
            attempts_for_motion += 1
            evaluation = _evaluate_motion_root_pair(metadata, spawn_index, payload)
            support_report = _support_surface_stay_on_report(
                spawn_pose,
                evaluation["trajectory_result"].get("transformed_frames", []),
            )
            if support_report is not None:
                evaluation["trajectory_result"]["support_surface_stay_on_report"] = support_report
                if not bool(support_report.get("valid", False)):
                    evaluation["trajectory_result"]["pass"] = False
                    reason = support_report.get("reason") or "trajectory_leaves_support_surface"
                    evaluation["trajectory_result"].setdefault("reasons", []).append(str(reason))
            row = _single_pair_row(evaluation, spawn_index, motion_root_path)
            _spawn_yaw_score, spawn_yaw_report = _spawn_yaw_priority_score(
                metadata,
                spawn_pose,
                mode=spawn_yaw_prior_mode,
                near_wall_m=spawn_yaw_near_wall_m,
                bedlam_forward_yaw_offset_deg=bedlam_forward_yaw_offset_deg,
            )
            row["spawn_yaw_priority"] = spawn_yaw_report
            all_results.append(row)
            if row["pass"]:
                valid_by_room[row["room"]].append(row)
                valid_for_motion += 1
                valid_for_room[row["room"]] += 1
                geometry_cache[row["pair_key"]] = {
                    "swept_polygon": evaluation["trajectory_result"]["swept_polygon"],
                    "transformed_frames": list(
                        evaluation["trajectory_result"].get("transformed_frames", [])
                    ),
                    "transformed_skeleton_frames": _transform_skeleton_frames_to_spawn(
                        skeleton_payloads_by_motion_id.get(
                            _normalize_motion_id(motion_id),
                            {},
                        ),
                        spawn_pose,
                    ) if str(interhuman_shape) == "smplx_skeleton" else [],
                    "row": row,
                }

    return motion_payloads, all_results, dict(valid_by_room), geometry_cache


def _two_human_group_row(
    room_name,
    left_row,
    right_row,
    interhuman_mode,
    interhuman_shape,
    interhuman_capsule_radius_m,
    overlap_area=None,
    min_distance_m=None,
    min_root_xy_distance_m=None,
    min_capsule_distance_m=None,
    capsule_clearance_m=None,
    skeleton_distance_m=None,
    skeleton_clearance_m=None,
    skeleton_required_threshold_m=None,
    skeleton_left_segment=None,
    skeleton_right_segment=None,
    min_distance_frame_index=None,
    min_distance_left_frame_index=None,
    min_distance_right_frame_index=None,
    min_distance_frame_offset=None,
    interhuman_window_frames=None,
):
    left_motion = left_row["motion_id"]
    right_motion = right_row["motion_id"]
    left_spawn = left_row["spawn_index"]
    right_spawn = right_row["spawn_index"]
    group_id = (
        f"{room_name}__spawn{left_spawn:03d}_{left_motion}__"
        f"spawn{right_spawn:03d}_{right_motion}"
    )
    return {
        "group_id": group_id,
        "room": room_name,
        "humans": [
            {
                "spawn_index": left_spawn,
                "motion_id": left_motion,
                "spawn_pose": left_row["spawn_pose"],
                "motion_root_path": left_row["motion_root_path"],
            },
            {
                "spawn_index": right_spawn,
                "motion_id": right_motion,
                "spawn_pose": right_row["spawn_pose"],
                "motion_root_path": right_row["motion_root_path"],
            },
        ],
        "interhuman_mode": interhuman_mode,
        "interhuman_shape": str(interhuman_shape),
        "interhuman_capsule_radius_m": float(interhuman_capsule_radius_m),
        "interhuman_overlap_area_m2": None
        if overlap_area is None
        else float(overlap_area),
        "min_interhuman_distance_m": None
        if min_distance_m is None
        else float(min_distance_m),
        "min_interhuman_root_xy_distance_m": None
        if min_root_xy_distance_m is None
        else float(min_root_xy_distance_m),
        "min_interhuman_capsule_distance_m": None
        if min_capsule_distance_m is None
        else float(min_capsule_distance_m),
        "capsule_clearance_m": None
        if capsule_clearance_m is None
        else float(capsule_clearance_m),
        "min_interhuman_skeleton_distance_m": None
        if skeleton_distance_m is None
        else float(skeleton_distance_m),
        "skeleton_clearance_m": None
        if skeleton_clearance_m is None
        else float(skeleton_clearance_m),
        "skeleton_required_threshold_m": None
        if skeleton_required_threshold_m is None
        else float(skeleton_required_threshold_m),
        "skeleton_left_segment": skeleton_left_segment,
        "skeleton_right_segment": skeleton_right_segment,
        "min_interhuman_distance_frame_index": None
        if min_distance_frame_index is None
        else int(min_distance_frame_index),
        "min_interhuman_distance_left_frame_index": None
        if min_distance_left_frame_index is None
        else int(min_distance_left_frame_index),
        "min_interhuman_distance_right_frame_index": None
        if min_distance_right_frame_index is None
        else int(min_distance_right_frame_index),
        "min_interhuman_distance_frame_offset": None
        if min_distance_frame_offset is None
        else int(min_distance_frame_offset),
        "interhuman_window_frames": None
        if interhuman_window_frames is None
        else int(interhuman_window_frames),
        "pass": True,
        "reasons": [],
    }


def _failed_two_human_row(
    room_name,
    left_row,
    right_row,
    interhuman_mode,
    interhuman_shape,
    interhuman_capsule_radius_m,
    required_threshold_m,
    min_distance_m=None,
    min_root_xy_distance_m=None,
    min_capsule_distance_m=None,
    capsule_clearance_m=None,
    skeleton_distance_m=None,
    skeleton_clearance_m=None,
    skeleton_required_threshold_m=None,
    skeleton_left_segment=None,
    skeleton_right_segment=None,
    min_distance_frame_index=None,
    min_distance_left_frame_index=None,
    min_distance_right_frame_index=None,
    min_distance_frame_offset=None,
    interhuman_window_frames=None,
    overlap_area=None,
):
    left_motion = left_row["motion_id"]
    right_motion = right_row["motion_id"]
    left_spawn = left_row["spawn_index"]
    right_spawn = right_row["spawn_index"]
    distance_gap_m = None
    if min_distance_m is not None:
        distance_gap_m = float(min_distance_m) - float(required_threshold_m)
    return {
        "room": room_name,
        "interhuman_mode": interhuman_mode,
        "interhuman_shape": str(interhuman_shape),
        "interhuman_capsule_radius_m": float(interhuman_capsule_radius_m),
        "human_a": {
            "spawn_index": left_spawn,
            "motion_id": left_motion,
            "motion_root_path": left_row["motion_root_path"],
            "single_valid": bool(left_row["pass"]),
        },
        "human_b": {
            "spawn_index": right_spawn,
            "motion_id": right_motion,
            "motion_root_path": right_row["motion_root_path"],
            "single_valid": bool(right_row["pass"]),
        },
        "min_interhuman_distance_m": None
        if min_distance_m is None
        else float(min_distance_m),
        "min_interhuman_root_xy_distance_m": None
        if min_root_xy_distance_m is None
        else float(min_root_xy_distance_m),
        "min_interhuman_capsule_distance_m": None
        if min_capsule_distance_m is None
        else float(min_capsule_distance_m),
        "capsule_clearance_m": None
        if capsule_clearance_m is None
        else float(capsule_clearance_m),
        "min_interhuman_skeleton_distance_m": None
        if skeleton_distance_m is None
        else float(skeleton_distance_m),
        "skeleton_clearance_m": None
        if skeleton_clearance_m is None
        else float(skeleton_clearance_m),
        "skeleton_required_threshold_m": None
        if skeleton_required_threshold_m is None
        else float(skeleton_required_threshold_m),
        "skeleton_left_segment": skeleton_left_segment,
        "skeleton_right_segment": skeleton_right_segment,
        "min_interhuman_distance_frame_index": None
        if min_distance_frame_index is None
        else int(min_distance_frame_index),
        "min_interhuman_distance_left_frame_index": None
        if min_distance_left_frame_index is None
        else int(min_distance_left_frame_index),
        "min_interhuman_distance_right_frame_index": None
        if min_distance_right_frame_index is None
        else int(min_distance_right_frame_index),
        "min_interhuman_distance_frame_offset": None
        if min_distance_frame_offset is None
        else int(min_distance_frame_offset),
        "interhuman_window_frames": None
        if interhuman_window_frames is None
        else int(interhuman_window_frames),
        "required_threshold_m": float(required_threshold_m),
        "distance_gap_m": distance_gap_m,
        "interhuman_overlap_area_m2": None
        if overlap_area is None
        else float(overlap_area),
    }


def _pair_key_for_human_entry(room_name, human_entry):
    return (
        f"{room_name}::{int(human_entry['spawn_index'])}::"
        f"{str(human_entry['motion_root_path'])}"
    )


def _group_row_from_members(
    room_name,
    member_rows,
    pair_metrics,
    interhuman_mode,
):
    def _optional_float(value):
        if value is None:
            return None
        return float(value)

    def _optional_int(value):
        if value is None:
            return None
        return int(value)

    sorted_members = sorted(
        member_rows,
        key=lambda row: (
            int(row["spawn_index"]),
            str(row["motion_id"]),
            str(row["motion_root_path"]),
        ),
    )
    group_id = "__".join(
        [
            room_name,
            f"{len(sorted_members)}h",
            *[
                f"spawn{int(row['spawn_index']):03d}_{str(row['motion_id'])}"
                for row in sorted_members
            ],
        ]
    )
    min_pair_metric = None
    if pair_metrics:
        min_pair_metric = min(
            pair_metrics,
            key=lambda row: float(row.get("min_interhuman_distance_m") or float("inf")),
        )
    return {
        "group_id": group_id,
        "room": room_name,
        "human_count": len(sorted_members),
        "humans": [
            {
                "spawn_index": int(row["spawn_index"]),
                "motion_id": row["motion_id"],
                "spawn_pose": row["spawn_pose"],
                "motion_root_path": row["motion_root_path"],
            }
            for row in sorted_members
        ],
        "interhuman_mode": interhuman_mode,
        "interhuman_shape": None
        if min_pair_metric is None
        else str(min_pair_metric.get("interhuman_shape")),
        "interhuman_capsule_radius_m": None
        if min_pair_metric is None
        else _optional_float(min_pair_metric.get("interhuman_capsule_radius_m")),
        "interhuman_overlap_area_m2": None,
        "min_interhuman_distance_m": None
        if min_pair_metric is None
        else _optional_float(min_pair_metric.get("min_interhuman_distance_m")),
        "min_interhuman_root_xy_distance_m": None
        if min_pair_metric is None
        else _optional_float(min_pair_metric.get("min_interhuman_root_xy_distance_m")),
        "min_interhuman_capsule_distance_m": None
        if min_pair_metric is None
        else _optional_float(min_pair_metric.get("min_interhuman_capsule_distance_m")),
        "capsule_clearance_m": None
        if min_pair_metric is None
        else _optional_float(min_pair_metric.get("capsule_clearance_m")),
        "min_interhuman_skeleton_distance_m": None
        if min_pair_metric is None
        else _optional_float(min_pair_metric.get("min_interhuman_skeleton_distance_m")),
        "skeleton_clearance_m": None
        if min_pair_metric is None
        else _optional_float(min_pair_metric.get("skeleton_clearance_m")),
        "skeleton_required_threshold_m": None
        if min_pair_metric is None
        else _optional_float(min_pair_metric.get("skeleton_required_threshold_m")),
        "skeleton_left_segment": None
        if min_pair_metric is None
        else min_pair_metric.get("skeleton_left_segment"),
        "skeleton_right_segment": None
        if min_pair_metric is None
        else min_pair_metric.get("skeleton_right_segment"),
        "min_interhuman_distance_frame_index": None
        if min_pair_metric is None
        else _optional_int(min_pair_metric.get("min_interhuman_distance_frame_index")),
        "min_interhuman_distance_left_frame_index": None
        if min_pair_metric is None
        else _optional_int(min_pair_metric.get("min_interhuman_distance_left_frame_index")),
        "min_interhuman_distance_right_frame_index": None
        if min_pair_metric is None
        else _optional_int(min_pair_metric.get("min_interhuman_distance_right_frame_index")),
        "min_interhuman_distance_frame_offset": None
        if min_pair_metric is None
        else _optional_int(min_pair_metric.get("min_interhuman_distance_frame_offset")),
        "interhuman_window_frames": None
        if min_pair_metric is None
        else _optional_int(min_pair_metric.get("interhuman_window_frames")),
        "pairwise_validation_pairs": [
            {
                "left_spawn_index": int(metric["humans"][0]["spawn_index"]),
                "left_motion_id": metric["humans"][0]["motion_id"],
                "right_spawn_index": int(metric["humans"][1]["spawn_index"]),
                "right_motion_id": metric["humans"][1]["motion_id"],
                "interhuman_shape": metric.get("interhuman_shape"),
                "interhuman_capsule_radius_m": metric.get("interhuman_capsule_radius_m"),
                "min_interhuman_distance_m": metric.get("min_interhuman_distance_m"),
                "min_interhuman_root_xy_distance_m": metric.get(
                    "min_interhuman_root_xy_distance_m"
                ),
                "min_interhuman_capsule_distance_m": metric.get(
                    "min_interhuman_capsule_distance_m"
                ),
                "capsule_clearance_m": metric.get("capsule_clearance_m"),
                "min_interhuman_skeleton_distance_m": metric.get(
                    "min_interhuman_skeleton_distance_m"
                ),
                "skeleton_clearance_m": metric.get("skeleton_clearance_m"),
                "skeleton_required_threshold_m": metric.get("skeleton_required_threshold_m"),
                "skeleton_left_segment": metric.get("skeleton_left_segment"),
                "skeleton_right_segment": metric.get("skeleton_right_segment"),
                "min_interhuman_distance_frame_index": metric.get(
                    "min_interhuman_distance_frame_index"
                ),
                "min_interhuman_distance_left_frame_index": metric.get(
                    "min_interhuman_distance_left_frame_index"
                ),
                "min_interhuman_distance_right_frame_index": metric.get(
                    "min_interhuman_distance_right_frame_index"
                ),
                "min_interhuman_distance_frame_offset": metric.get(
                    "min_interhuman_distance_frame_offset"
                ),
                "interhuman_window_frames": metric.get("interhuman_window_frames"),
            }
            for metric in pair_metrics
        ],
        "pass": True,
        "reasons": [],
    }


def _normalized_frame_sample(frames, normalized_index, sample_count):
    if not frames:
        return None, None
    if len(frames) == 1 or sample_count <= 1:
        return 0, frames[0]
    t = float(normalized_index) / float(sample_count - 1)
    frame_index = int(round(t * (len(frames) - 1)))
    frame_index = max(0, min(frame_index, len(frames) - 1))
    return frame_index, frames[frame_index]


def _frame_base_z_m(frame, base_z_m):
    return float(base_z_m) + float(frame.get("world_z_m", 0.0))


def _frame_capsule_segment_3d(frame, base_z_m, capsule_height_m):
    # Ground-anchored vertical proxy, not anatomical joint zero.
    root_anchor = (
        float(frame["world_x_m"]),
        float(frame["world_y_m"]),
        _frame_base_z_m(frame, base_z_m),
    )
    head = (
        root_anchor[0],
        root_anchor[1],
        root_anchor[2] + float(capsule_height_m),
    )
    return root_anchor, head


def _dot3(left, right):
    return (
        float(left[0]) * float(right[0])
        + float(left[1]) * float(right[1])
        + float(left[2]) * float(right[2])
    )


def _sub3(left, right):
    return (
        float(left[0]) - float(right[0]),
        float(left[1]) - float(right[1]),
        float(left[2]) - float(right[2]),
    )


def _segment_distance_3d(p0, p1, q0, q1, eps=1e-9):
    u = _sub3(p1, p0)
    v = _sub3(q1, q0)
    w = _sub3(p0, q0)
    a = _dot3(u, u)
    b = _dot3(u, v)
    c = _dot3(v, v)
    d = _dot3(u, w)
    e = _dot3(v, w)
    D = a * c - b * b
    sN = 0.0
    sD = D
    tN = 0.0
    tD = D

    if D < eps:
        sN = 0.0
        sD = 1.0
        tN = e
        tD = c
    else:
        sN = b * e - c * d
        tN = a * e - b * d
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c

    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN = (-d + b)
            sD = a

    sc = 0.0 if abs(sN) < eps else sN / sD
    tc = 0.0 if abs(tN) < eps else tN / tD
    dP = (
        w[0] + sc * u[0] - tc * v[0],
        w[1] + sc * u[1] - tc * v[1],
        w[2] + sc * u[2] - tc * v[2],
    )
    return float(math.sqrt(_dot3(dP, dP)))


def _interhuman_frame_metrics(
    left_frame,
    right_frame,
    left_base_z_m,
    right_base_z_m,
    interhuman_shape,
    interhuman_capsule_radius_m,
    interhuman_margin_m,
    capsule_height_m=CAPSULE_HEIGHT_M,
    left_skeleton_frame=None,
    right_skeleton_frame=None,
):
    root_dx = float(left_frame["world_x_m"]) - float(right_frame["world_x_m"])
    root_dy = float(left_frame["world_y_m"]) - float(right_frame["world_y_m"])
    root_xy_distance_m = float(math.hypot(root_dx, root_dy))
    left_seg = _frame_capsule_segment_3d(left_frame, left_base_z_m, capsule_height_m)
    right_seg = _frame_capsule_segment_3d(right_frame, right_base_z_m, capsule_height_m)
    capsule_distance_m = _segment_distance_3d(
        left_seg[0],
        left_seg[1],
        right_seg[0],
        right_seg[1],
    )
    capsule_required_threshold_m = (2.0 * float(interhuman_capsule_radius_m)) + float(interhuman_margin_m)
    required_threshold_m = capsule_required_threshold_m
    selected_distance_m = capsule_distance_m if str(interhuman_shape) == "capsule_3d" else root_xy_distance_m
    skeleton_distance_m = None
    skeleton_clearance_m = None
    skeleton_required_threshold_m = None
    skeleton_left_segment = None
    skeleton_right_segment = None
    if str(interhuman_shape) == "smplx_skeleton":
        left_joints = (left_skeleton_frame or {}).get("joints_m") or {}
        right_joints = (right_skeleton_frame or {}).get("joints_m") or {}
        best = None
        for left_name, left_a, left_b, left_radius in SMPLX_COLLISION_SEGMENTS:
            if left_a not in left_joints or left_b not in left_joints:
                continue
            for right_name, right_a, right_b, right_radius in SMPLX_COLLISION_SEGMENTS:
                if right_a not in right_joints or right_b not in right_joints:
                    continue
                segment_distance = _segment_distance_3d(
                    left_joints[left_a],
                    left_joints[left_b],
                    right_joints[right_a],
                    right_joints[right_b],
                )
                threshold = float(left_radius) + float(right_radius) + float(interhuman_margin_m)
                clearance = float(segment_distance - threshold)
                row = (
                    clearance,
                    float(segment_distance),
                    float(threshold),
                    left_name,
                    right_name,
                )
                if best is None or row[0] < best[0]:
                    best = row
        if best is not None:
            skeleton_clearance_m = float(best[0])
            skeleton_distance_m = float(best[1])
            skeleton_required_threshold_m = float(best[2])
            skeleton_left_segment = str(best[3])
            skeleton_right_segment = str(best[4])
            selected_distance_m = skeleton_distance_m
            required_threshold_m = skeleton_required_threshold_m
    return {
        "distance_m": float(selected_distance_m),
        "root_xy_distance_m": float(root_xy_distance_m),
        "capsule_distance_m": float(capsule_distance_m),
        "capsule_clearance_m": float(capsule_distance_m - capsule_required_threshold_m),
        "required_threshold_m": float(required_threshold_m),
        "skeleton_distance_m": skeleton_distance_m,
        "skeleton_clearance_m": skeleton_clearance_m,
        "skeleton_required_threshold_m": skeleton_required_threshold_m,
        "skeleton_left_segment": skeleton_left_segment,
        "skeleton_right_segment": skeleton_right_segment,
    }


def _synchronized_interhuman_metrics(
    left_frames,
    right_frames,
    left_skeleton_frames=None,
    right_skeleton_frames=None,
    left_base_z_m=0.0,
    right_base_z_m=0.0,
    temporal_window_frames=3,
    interhuman_shape="root_xy",
    interhuman_capsule_radius_m=CAPSULE_RADIUS_M,
    interhuman_margin_m=0.05,
):
    if not left_frames or not right_frames:
        return None
    left_skeleton_frames = list(left_skeleton_frames or [])
    right_skeleton_frames = list(right_skeleton_frames or [])
    if str(interhuman_shape) == "smplx_skeleton" and (not left_skeleton_frames or not right_skeleton_frames):
        return None
    if len(left_frames) != len(right_frames):
        raise ValueError("Inter-human proxies must share a timeline; normalized-length sampling is unsupported")
    if any(a.get("frame_index") != b.get("frame_index") for a, b in zip(left_frames, right_frames)):
        raise ValueError("Inter-human timeline indices differ")
    if left_skeleton_frames and len(left_skeleton_frames) != len(left_frames) or right_skeleton_frames and len(right_skeleton_frames) != len(right_frames):
        raise ValueError("Skeleton/root timelines differ")
    for roots, skeleton in [(left_frames, left_skeleton_frames), (right_frames, right_skeleton_frames)]:
        for index, root in enumerate(roots):
            if "frame_index" not in root or abs(float(root.get("timeline_time_seconds", root.get("time_sec", -1))) - int(root["frame_index"])/30.) > 1e-8:
                raise ValueError("Explicit 30Hz timeline coordinates required")
            if index and int(root["frame_index"]) != int(roots[index-1]["frame_index"])+1:
                raise ValueError("Nonuniform inter-human timeline unsupported")
            if skeleton and (skeleton[index].get("frame_index") != root["frame_index"] or abs(float(skeleton[index].get("timeline_time_seconds", skeleton[index].get("time_sec", -1))) - int(root["frame_index"])/30.) > 1e-8):
                raise ValueError("Skeleton/root timestamps differ")
    sample_count = len(left_frames)
    temporal_window_frames = max(0, int(temporal_window_frames))
    best = None
    for normalized_index in range(sample_count):
        left_frame_index, left_frame = normalized_index, left_frames[normalized_index]
        left_skeleton_frame = left_skeleton_frames[normalized_index] if left_skeleton_frames else None
        right_center_frame_index = normalized_index
        right_start = max(0, right_center_frame_index - temporal_window_frames)
        right_end = min(
            len(right_frames) - 1,
            right_center_frame_index + temporal_window_frames,
        )
        for right_frame_index in range(right_start, right_end + 1):
            right_frame = right_frames[right_frame_index]
            right_skeleton_frame = None
            if right_skeleton_frames:
                skeleton_index = right_frame_index
                right_skeleton_frame = right_skeleton_frames[skeleton_index]
            distance_metrics = _interhuman_frame_metrics(
                left_frame,
                right_frame,
                left_base_z_m=left_base_z_m,
                right_base_z_m=right_base_z_m,
                interhuman_shape=interhuman_shape,
                interhuman_capsule_radius_m=interhuman_capsule_radius_m,
                interhuman_margin_m=interhuman_margin_m,
                left_skeleton_frame=left_skeleton_frame,
                right_skeleton_frame=right_skeleton_frame,
            )
            row = {
                "distance_m": float(distance_metrics["distance_m"]),
                "root_xy_distance_m": float(distance_metrics["root_xy_distance_m"]),
                "capsule_distance_m": float(distance_metrics["capsule_distance_m"]),
                "capsule_clearance_m": float(distance_metrics["capsule_clearance_m"]),
                "required_threshold_m": float(distance_metrics["required_threshold_m"]),
                "skeleton_distance_m": distance_metrics.get("skeleton_distance_m"),
                "skeleton_clearance_m": distance_metrics.get("skeleton_clearance_m"),
                "skeleton_required_threshold_m": distance_metrics.get("skeleton_required_threshold_m"),
                "skeleton_left_segment": distance_metrics.get("skeleton_left_segment"),
                "skeleton_right_segment": distance_metrics.get("skeleton_right_segment"),
                "normalized_frame_index": int(normalized_index),  # Legacy field: array offset only.
                "timeline_frame_index": int(left_frame["frame_index"]),
                "timeline_time_seconds": int(left_frame["frame_index"])/30.,
                "synchronization_policy": "common_timeline_grid",
                "left_frame_index": int(left_frame["frame_index"]),
                "right_frame_index": int(right_frame["frame_index"]),
                "right_center_frame_index": int(right_frames[right_center_frame_index]["frame_index"]),
                "frame_offset": int(right_frame_index - right_center_frame_index),
                "temporal_window_frames": int(temporal_window_frames),
                "interhuman_shape": str(interhuman_shape),
                "interhuman_capsule_radius_m": float(interhuman_capsule_radius_m),
            }
            if best is None or row["distance_m"] < best["distance_m"]:
                best = row
    return best


def _build_multi_human_groups(
    valid_by_room,
    geometry_cache,
    interhuman_mode="synchronized",
    interhuman_shape="root_xy",
    overlap_eps=1e-6,
    interhuman_margin_m=0.05,
    interhuman_capsule_radius_m=CAPSULE_RADIUS_M,
    interhuman_window_frames=3,
    near_miss_limit=50,
    max_human_count=4,
    allow_duplicate_motion_in_group=False,
    max_interhuman_pair_attempts_per_room=0,
    target_interhuman_two_human_groups_per_room=0,
    max_multihuman_clique_combos_per_room_size=0,
):
    valid_two_human_groups_by_room = {}
    valid_groups_by_room = {}
    failed_near_misses_by_room = {}
    room_stats = {}
    max_human_count = int(max_human_count)
    if max_human_count < 2:
        # A single-human planner must not enter the O(N^2) inter-human
        # grouping stage at all.  Keep the per-room reports complete so the
        # rest of the planner can consume the same shape of result.
        for room_name, valid_rows in valid_by_room.items():
            valid_two_human_groups_by_room[room_name] = []
            valid_groups_by_room[room_name] = []
            failed_near_misses_by_room[room_name] = []
            room_stats[room_name] = {
                "valid_single_pairs": len(valid_rows),
                "attempted_two_human_pairs": 0,
                "valid_two_human_groups": 0,
                "valid_multi_human_groups": 0,
                "valid_group_count_by_human_count": {},
                "interhuman_shape": str(interhuman_shape),
                "interhuman_capsule_radius_m": float(interhuman_capsule_radius_m),
                "required_threshold_m": None,
                "required_threshold_policy": "disabled_for_single_human_mode",
                "max_min_distance_m": None,
                "median_min_distance_m": None,
            }
        print(
            "BEDLAM360 planner progress: interhuman grouping skipped "
            f"max_human_count={max_human_count}",
            flush=True,
        )
        return (
            valid_two_human_groups_by_room,
            valid_groups_by_room,
            failed_near_misses_by_room,
            room_stats,
        )
    for room_name, valid_rows in valid_by_room.items():
        room_groups = []
        pair_groups = []
        pair_lookup = {}
        room_failed = []
        min_distances = []
        attempted_pair_count = 0
        required_threshold_m = (2.0 * float(interhuman_capsule_radius_m)) + float(
            interhuman_margin_m
        )
        total_pair_combinations = (len(valid_rows) * max(0, len(valid_rows) - 1)) // 2
        print(
            "BEDLAM360 planner progress: interhuman grouping start "
            f"room={room_name} "
            f"valid_single_pairs={len(valid_rows)} "
            f"two_human_pair_combinations={total_pair_combinations} "
            f"max_human_count={max_human_count} "
            f"max_pair_attempts={int(max_interhuman_pair_attempts_per_room or 0)} "
            f"target_two_human_groups={int(target_interhuman_two_human_groups_per_room or 0)} "
            f"max_clique_combos_per_room_size={int(max_multihuman_clique_combos_per_room_size or 0)}",
            flush=True,
        )
        for left_row, right_row in combinations(valid_rows, 2):
            if left_row["spawn_index"] == right_row["spawn_index"]:
                continue
            attempted_pair_count += 1
            if (
                int(max_interhuman_pair_attempts_per_room or 0) > 0
                and attempted_pair_count > int(max_interhuman_pair_attempts_per_room)
            ):
                print(
                    "BEDLAM360 planner progress: interhuman pairs budget reached "
                    f"room={room_name} "
                    f"attempted={attempted_pair_count - 1}/{total_pair_combinations} "
                    f"valid_two_human_groups={len(pair_groups)} "
                    f"failed_near_misses_seen={len(room_failed)} "
                    f"max_interhuman_pair_attempts_per_room={int(max_interhuman_pair_attempts_per_room)}",
                    flush=True,
                )
                break
            if attempted_pair_count == total_pair_combinations or attempted_pair_count % 250 == 0:
                print(
                    "BEDLAM360 planner progress: interhuman pairs "
                    f"room={room_name} "
                    f"attempted={attempted_pair_count}/{total_pair_combinations} "
                    f"valid_two_human_groups={len(pair_groups)} "
                    f"failed_near_misses_seen={len(room_failed)}",
                    flush=True,
                )
            left_key = left_row["pair_key"]
            right_key = right_row["pair_key"]
            left_geom = geometry_cache.get(left_key)
            right_geom = geometry_cache.get(right_key)
            if left_geom is None or right_geom is None:
                continue
            if interhuman_mode == "swept":
                overlap_area = left_geom["swept_polygon"].intersection(
                    right_geom["swept_polygon"]
                ).area
                if overlap_area > overlap_eps:
                    room_failed.append(
                        _failed_two_human_row(
                            room_name,
                            left_row,
                            right_row,
                            interhuman_mode=interhuman_mode,
                            interhuman_shape=interhuman_shape,
                            interhuman_capsule_radius_m=interhuman_capsule_radius_m,
                            required_threshold_m=required_threshold_m,
                            overlap_area=overlap_area,
                        )
                    )
                    continue
                pair_group = _two_human_group_row(
                    room_name,
                    left_row,
                    right_row,
                    interhuman_mode=interhuman_mode,
                    interhuman_shape=interhuman_shape,
                    interhuman_capsule_radius_m=interhuman_capsule_radius_m,
                    overlap_area=overlap_area,
                )
            else:
                left_spawn_pose = left_row.get("spawn_pose") or {}
                right_spawn_pose = right_row.get("spawn_pose") or {}
                left_base_z_m = float((left_spawn_pose.get("position_xyz_m") or [0.0, 0.0, 0.0])[2])
                right_base_z_m = float((right_spawn_pose.get("position_xyz_m") or [0.0, 0.0, 0.0])[2])
                metrics = _synchronized_interhuman_metrics(
                    left_geom.get("transformed_frames", []),
                    right_geom.get("transformed_frames", []),
                    left_skeleton_frames=left_geom.get("transformed_skeleton_frames", []),
                    right_skeleton_frames=right_geom.get("transformed_skeleton_frames", []),
                    left_base_z_m=left_base_z_m,
                    right_base_z_m=right_base_z_m,
                    temporal_window_frames=interhuman_window_frames,
                    interhuman_shape=interhuman_shape,
                    interhuman_capsule_radius_m=interhuman_capsule_radius_m,
                    interhuman_margin_m=interhuman_margin_m,
                )
                if metrics is None:
                    continue
                min_distances.append(metrics["distance_m"])
                pair_required_threshold_m = float(metrics.get("required_threshold_m", required_threshold_m))
                if metrics["distance_m"] < pair_required_threshold_m:
                    if len(room_failed) < 8:
                        print(
                            "BEDLAM360 interhuman temporal reject: "
                            f"room={room_name} "
                            f"shape={str(interhuman_shape)} "
                            f"left_spawn={int(left_row['spawn_index'])} "
                            f"right_spawn={int(right_row['spawn_index'])} "
                            f"selected_dist_m={metrics['distance_m']:.4f} "
                            f"root_xy_dist_m={metrics['root_xy_distance_m']:.4f} "
                            f"capsule_dist_m={metrics['capsule_distance_m']:.4f} "
                            f"capsule_clearance_m={metrics['capsule_clearance_m']:.4f} "
                            f"skeleton_dist_m={metrics.get('skeleton_distance_m')} "
                            f"skeleton_clearance_m={metrics.get('skeleton_clearance_m')} "
                            f"skeleton_segments={metrics.get('skeleton_left_segment')}/{metrics.get('skeleton_right_segment')} "
                            f"threshold_m={pair_required_threshold_m:.4f} "
                            f"left_frame={int(metrics['left_frame_index'])} "
                            f"right_frame={int(metrics['right_frame_index'])} "
                            f"offset={int(metrics['frame_offset'])} "
                            f"window={int(metrics['temporal_window_frames'])}"
                        )
                    room_failed.append(
                        _failed_two_human_row(
                            room_name,
                            left_row,
                            right_row,
                            interhuman_mode=interhuman_mode,
                            interhuman_shape=interhuman_shape,
                            interhuman_capsule_radius_m=interhuman_capsule_radius_m,
                            required_threshold_m=pair_required_threshold_m,
                            min_distance_m=metrics["distance_m"],
                            min_root_xy_distance_m=metrics["root_xy_distance_m"],
                            min_capsule_distance_m=metrics["capsule_distance_m"],
                            capsule_clearance_m=metrics["capsule_clearance_m"],
                            skeleton_distance_m=metrics.get("skeleton_distance_m"),
                            skeleton_clearance_m=metrics.get("skeleton_clearance_m"),
                            skeleton_required_threshold_m=metrics.get("skeleton_required_threshold_m"),
                            skeleton_left_segment=metrics.get("skeleton_left_segment"),
                            skeleton_right_segment=metrics.get("skeleton_right_segment"),
                            min_distance_frame_index=metrics["normalized_frame_index"],
                            min_distance_left_frame_index=metrics["left_frame_index"],
                            min_distance_right_frame_index=metrics["right_frame_index"],
                            min_distance_frame_offset=metrics["frame_offset"],
                            interhuman_window_frames=metrics["temporal_window_frames"],
                        )
                    )
                    continue
                pair_group = _two_human_group_row(
                    room_name,
                    left_row,
                    right_row,
                    interhuman_mode=interhuman_mode,
                    interhuman_shape=interhuman_shape,
                    interhuman_capsule_radius_m=interhuman_capsule_radius_m,
                    min_distance_m=metrics["distance_m"],
                    min_root_xy_distance_m=metrics["root_xy_distance_m"],
                    min_capsule_distance_m=metrics["capsule_distance_m"],
                    capsule_clearance_m=metrics["capsule_clearance_m"],
                    skeleton_distance_m=metrics.get("skeleton_distance_m"),
                    skeleton_clearance_m=metrics.get("skeleton_clearance_m"),
                    skeleton_required_threshold_m=metrics.get("skeleton_required_threshold_m"),
                    skeleton_left_segment=metrics.get("skeleton_left_segment"),
                    skeleton_right_segment=metrics.get("skeleton_right_segment"),
                    min_distance_frame_index=metrics["normalized_frame_index"],
                    min_distance_left_frame_index=metrics["left_frame_index"],
                    min_distance_right_frame_index=metrics["right_frame_index"],
                    min_distance_frame_offset=metrics["frame_offset"],
                    interhuman_window_frames=metrics["temporal_window_frames"],
                )
            pair_groups.append(pair_group)
            room_groups.append(pair_group)
            pair_lookup[frozenset((left_key, right_key))] = pair_group
            if (
                int(target_interhuman_two_human_groups_per_room or 0) > 0
                and len(pair_groups) >= int(target_interhuman_two_human_groups_per_room)
            ):
                print(
                    "BEDLAM360 planner progress: interhuman pairs target reached "
                    f"room={room_name} "
                    f"attempted={attempted_pair_count}/{total_pair_combinations} "
                    f"valid_two_human_groups={len(pair_groups)} "
                    f"failed_near_misses_seen={len(room_failed)} "
                    f"target_interhuman_two_human_groups_per_room={int(target_interhuman_two_human_groups_per_room)}",
                    flush=True,
                )
                break

        valid_two_human_groups_by_room[room_name] = list(pair_groups)

        adjacency = defaultdict(set)
        for group in pair_groups:
            left_key = _pair_key_for_human_entry(room_name, group["humans"][0])
            right_key = _pair_key_for_human_entry(room_name, group["humans"][1])
            adjacency[left_key].add(right_key)
            adjacency[right_key].add(left_key)

        row_by_key = {row["pair_key"]: row for row in valid_rows}
        node_keys = sorted(row_by_key.keys())
        for group_size in range(3, max_human_count + 1):
            attempted_combos = 0
            accepted_combos = 0
            total_combos = math.comb(len(node_keys), group_size) if len(node_keys) >= group_size else 0
            print(
                "BEDLAM360 planner progress: multi-human clique search start "
                f"room={room_name} "
                f"group_size={group_size} "
                f"candidate_nodes={len(node_keys)} "
                f"combo_count={total_combos}",
                flush=True,
            )
            for combo_keys in combinations(node_keys, group_size):
                attempted_combos += 1
                if (
                    int(max_multihuman_clique_combos_per_room_size or 0) > 0
                    and attempted_combos > int(max_multihuman_clique_combos_per_room_size)
                ):
                    print(
                        "BEDLAM360 planner progress: multi-human clique budget reached "
                        f"room={room_name} "
                        f"group_size={group_size} "
                        f"attempted={attempted_combos - 1}/{total_combos} "
                        f"accepted={accepted_combos} "
                        f"valid_multi_human_groups_total={len(room_groups)} "
                        f"max_multihuman_clique_combos_per_room_size={int(max_multihuman_clique_combos_per_room_size)}",
                        flush=True,
                    )
                    break
                if attempted_combos == total_combos or attempted_combos % 5000 == 0:
                    print(
                        "BEDLAM360 planner progress: multi-human clique search "
                        f"room={room_name} "
                        f"group_size={group_size} "
                        f"attempted={attempted_combos}/{total_combos} "
                        f"accepted={accepted_combos} "
                        f"valid_multi_human_groups_total={len(room_groups)}",
                        flush=True,
                    )
                combo_rows = [row_by_key[key] for key in combo_keys]
                spawn_indices = [int(row["spawn_index"]) for row in combo_rows]
                if len(set(spawn_indices)) != len(spawn_indices):
                    continue
                motion_ids = [_normalize_motion_id(row["motion_id"]) for row in combo_rows]
                if (not allow_duplicate_motion_in_group) and len(set(motion_ids)) != len(motion_ids):
                    continue
                pair_metrics = []
                is_clique = True
                for left_key, right_key in combinations(combo_keys, 2):
                    if right_key not in adjacency.get(left_key, set()):
                        is_clique = False
                        break
                    pair_metric = pair_lookup.get(frozenset((left_key, right_key)))
                    if pair_metric is None:
                        is_clique = False
                        break
                    pair_metrics.append(pair_metric)
                if not is_clique:
                    continue
                room_groups.append(
                    _group_row_from_members(
                        room_name,
                        combo_rows,
                        pair_metrics,
                        interhuman_mode,
                    )
                )
                accepted_combos += 1

        valid_groups_by_room[room_name] = room_groups
        print(
            "BEDLAM360 planner progress: interhuman grouping done "
            f"room={room_name} "
            f"attempted_two_human_pairs={attempted_pair_count} "
            f"valid_two_human_groups={len(pair_groups)} "
            f"valid_multi_human_groups={len(room_groups)} "
            f"failed_near_misses={len(room_failed)}",
            flush=True,
        )
        room_failed.sort(
            key=lambda row: (
                -float("-inf")
                if row["distance_gap_m"] is None
                else row["distance_gap_m"]
            ),
            reverse=True,
        )
        failed_near_misses_by_room[room_name] = room_failed[: int(near_miss_limit)]
        room_stats[room_name] = {
            "valid_single_pairs": len(valid_rows),
            "attempted_two_human_pairs": attempted_pair_count,
            "valid_two_human_groups": len(pair_groups),
            "valid_multi_human_groups": len(room_groups),
            "valid_group_count_by_human_count": {
                str(human_count): sum(
                    1
                    for group in room_groups
                    if int(group.get("human_count", 2)) == human_count
                )
                for human_count in range(2, max_human_count + 1)
            },
            "interhuman_shape": str(interhuman_shape),
            "interhuman_capsule_radius_m": float(interhuman_capsule_radius_m),
            "required_threshold_m": None
            if str(interhuman_shape) == "smplx_skeleton"
            else float(required_threshold_m),
            "required_threshold_policy": "per_segment_radius_plus_margin"
            if str(interhuman_shape) == "smplx_skeleton"
            else "2*capsule_radius_plus_margin",
            "max_min_distance_m": None
            if not min_distances
            else float(max(min_distances)),
            "median_min_distance_m": None
            if not min_distances
            else float(median(min_distances)),
        }
    return (
        valid_two_human_groups_by_room,
        valid_groups_by_room,
        failed_near_misses_by_room,
        room_stats,
    )


def _expand_pair_groups_to_multi_groups(
    valid_by_room,
    valid_two_by_room,
    max_human_count=4,
    allow_duplicate_motion_in_group=False,
):
    max_human_count = int(max_human_count)
    if max_human_count < 2:
        return (
            {room_name: [] for room_name in valid_by_room},
            {room_name: [] for room_name in valid_by_room},
            {
                room_name: {
                    "valid_single_pairs": len(valid_rows),
                    "valid_two_human_groups": 0,
                    "valid_multi_human_groups": 0,
                }
                for room_name, valid_rows in valid_by_room.items()
            },
        )
    valid_groups_by_room = {}
    room_stats = {}
    for room_name, valid_rows in valid_by_room.items():
        pair_groups = list(valid_two_by_room.get(room_name, []))
        room_groups = list(pair_groups)
        pair_lookup = {}
        adjacency = defaultdict(set)
        row_by_key = {row["pair_key"]: row for row in valid_rows}
        for group in pair_groups:
            if len(group.get("humans", [])) != 2:
                continue
            left_key = _pair_key_for_human_entry(room_name, group["humans"][0])
            right_key = _pair_key_for_human_entry(room_name, group["humans"][1])
            pair_lookup[frozenset((left_key, right_key))] = group
            adjacency[left_key].add(right_key)
            adjacency[right_key].add(left_key)
        node_keys = sorted(row_by_key.keys())
        for group_size in range(3, max_human_count + 1):
            for combo_keys in combinations(node_keys, group_size):
                combo_rows = [row_by_key[key] for key in combo_keys]
                spawn_indices = [int(row["spawn_index"]) for row in combo_rows]
                if len(set(spawn_indices)) != len(spawn_indices):
                    continue
                motion_ids = [_normalize_motion_id(row["motion_id"]) for row in combo_rows]
                if (not allow_duplicate_motion_in_group) and len(set(motion_ids)) != len(motion_ids):
                    continue
                pair_metrics = []
                is_clique = True
                for left_key, right_key in combinations(combo_keys, 2):
                    if right_key not in adjacency.get(left_key, set()):
                        is_clique = False
                        break
                    pair_metric = pair_lookup.get(frozenset((left_key, right_key)))
                    if pair_metric is None:
                        is_clique = False
                        break
                    pair_metrics.append(pair_metric)
                if not is_clique:
                    continue
                room_groups.append(
                    _group_row_from_members(
                        room_name,
                        combo_rows,
                        pair_metrics,
                        pair_groups[0].get("interhuman_mode") if pair_groups else "synchronized",
                    )
                )
        valid_groups_by_room[room_name] = room_groups
        room_stats[room_name] = {
            "valid_single_pairs": len(valid_rows),
            "valid_two_human_groups": len(pair_groups),
            "valid_multi_human_groups": len(room_groups),
            "valid_group_count_by_human_count": {
                str(human_count): sum(
                    1
                    for group in room_groups
                    if int(group.get("human_count", 2)) == human_count
                )
                for human_count in range(2, max_human_count + 1)
            },
        }
    return valid_groups_by_room, room_stats


def _valid_single_pairs_payload(metadata_path, metadata, valid_by_room, proxy_playback=None):
    rooms_payload = []
    grouped_spawns = _group_spawn_poses_by_room(metadata)
    room_names = sorted(room.get("name") for room in metadata.get("rooms", []))
    for room_name in room_names:
        room_record = _find_room(metadata, room_name)
        rooms_payload.append(
            {
                "room": _room_summary(room_record),
                "spawn_poses": grouped_spawns.get(room_name, []),
                "valid_pairs": valid_by_room.get(room_name, []),
            }
        )
    return {
        "scene_path": str(metadata_path),
        "proxy_contract": proxy_geometry.CONTRACT,
        "proxy_playback": dict(proxy_playback or {}),
        "capsule_radius_m": CAPSULE_RADIUS_M,
        "capsule_height_m": CAPSULE_HEIGHT_M,
        "room_count": len(metadata.get("rooms", [])),
        "spawn_pose_count": len(metadata.get("spawn_poses", [])),
        "rooms": rooms_payload,
    }


def _all_single_pair_results_payload(metadata_path, metadata, motion_payloads, all_results):
    return {
        "scene_path": str(metadata_path),
        "capsule_radius_m": CAPSULE_RADIUS_M,
        "capsule_height_m": CAPSULE_HEIGHT_M,
        "room_count": len(metadata.get("rooms", [])),
        "spawn_pose_count": len(metadata.get("spawn_poses", [])),
        "motion_count": len(motion_payloads),
        "motions": [_motion_summary(path, payload) for path, payload in motion_payloads],
        "results": all_results,
    }


def _valid_two_human_groups_payload(
    metadata_path,
    metadata,
    valid_groups_by_room,
    interhuman_mode,
    interhuman_shape,
    interhuman_margin_m,
    interhuman_capsule_radius_m,
    interhuman_window_frames,
):
    grouped_spawns = _group_spawn_poses_by_room(metadata)
    rooms_payload = []
    room_names = sorted(room.get("name") for room in metadata.get("rooms", []))
    for room_name in room_names:
        room_record = _find_room(metadata, room_name)
        rooms_payload.append(
            {
                "room": _room_summary(room_record),
                "spawn_poses": grouped_spawns.get(room_name, []),
                "valid_two_human_groups": valid_groups_by_room.get(room_name, []),
            }
        )
    return {
        "scene_path": str(metadata_path),
        "capsule_radius_m": CAPSULE_RADIUS_M,
        "capsule_height_m": CAPSULE_HEIGHT_M,
        "interhuman_mode": interhuman_mode,
        "interhuman_shape": str(interhuman_shape),
        "interhuman_margin_m": float(interhuman_margin_m),
        "interhuman_capsule_radius_m": float(interhuman_capsule_radius_m),
        "interhuman_window_frames": int(interhuman_window_frames),
        "room_count": len(metadata.get("rooms", [])),
        "spawn_pose_count": len(metadata.get("spawn_poses", [])),
        "rooms": rooms_payload,
    }


def _valid_multi_human_groups_payload(
    metadata_path,
    metadata,
    valid_groups_by_room,
    interhuman_mode,
    interhuman_shape,
    interhuman_margin_m,
    interhuman_capsule_radius_m,
    interhuman_window_frames,
):
    grouped_spawns = _group_spawn_poses_by_room(metadata)
    rooms_payload = []
    room_names = sorted(room.get("name") for room in metadata.get("rooms", []))
    for room_name in room_names:
        room_record = _find_room(metadata, room_name)
        rooms_payload.append(
            {
                "room": _room_summary(room_record),
                "spawn_poses": grouped_spawns.get(room_name, []),
                "valid_multi_human_groups": valid_groups_by_room.get(room_name, []),
            }
        )
    return {
        "scene_path": str(metadata_path),
        "capsule_radius_m": CAPSULE_RADIUS_M,
        "capsule_height_m": CAPSULE_HEIGHT_M,
        "interhuman_mode": interhuman_mode,
        "interhuman_shape": str(interhuman_shape),
        "interhuman_margin_m": float(interhuman_margin_m),
        "interhuman_capsule_radius_m": float(interhuman_capsule_radius_m),
        "interhuman_window_frames": int(interhuman_window_frames),
        "room_count": len(metadata.get("rooms", [])),
        "spawn_pose_count": len(metadata.get("spawn_poses", [])),
        "rooms": rooms_payload,
    }


def _failed_two_human_near_misses_payload(
    metadata_path,
    metadata,
    failed_near_misses_by_room,
    room_stats,
    interhuman_mode,
    interhuman_shape,
    interhuman_margin_m,
    interhuman_capsule_radius_m,
    interhuman_window_frames,
):
    grouped_spawns = _group_spawn_poses_by_room(metadata)
    rooms_payload = []
    room_names = sorted(room.get("name") for room in metadata.get("rooms", []))
    for room_name in room_names:
        room_record = _find_room(metadata, room_name)
        rooms_payload.append(
            {
                "room": _room_summary(room_record),
                "spawn_poses": grouped_spawns.get(room_name, []),
                "stats": room_stats.get(room_name, {}),
                "near_misses": failed_near_misses_by_room.get(room_name, []),
            }
        )
    return {
        "scene_path": str(metadata_path),
        "capsule_radius_m": CAPSULE_RADIUS_M,
        "capsule_height_m": CAPSULE_HEIGHT_M,
        "interhuman_mode": interhuman_mode,
        "interhuman_shape": str(interhuman_shape),
        "interhuman_margin_m": float(interhuman_margin_m),
        "interhuman_capsule_radius_m": float(interhuman_capsule_radius_m),
        "interhuman_window_frames": int(interhuman_window_frames),
        "room_count": len(metadata.get("rooms", [])),
        "spawn_pose_count": len(metadata.get("spawn_poses", [])),
        "rooms": rooms_payload,
    }


def _print_summary(
    metadata,
    motion_payloads,
    valid_by_room,
    valid_groups_by_room,
    failed_near_misses_by_room,
    room_stats,
):
    print(f"Rooms: {len(metadata.get('rooms', []))}")
    print(f"Spawn poses: {len(metadata.get('spawn_poses', []))}")
    print(f"Motions: {len(motion_payloads)}")
    print("")
    print("room | spawn_poses | valid_single_pairs | valid_multi_human_groups")
    grouped_spawns = _group_spawn_poses_by_room(metadata)
    room_names = sorted(room.get("name") for room in metadata.get("rooms", []))
    for room_name in room_names:
        spawn_count = len(grouped_spawns.get(room_name, []))
        single_count = len(valid_by_room.get(room_name, []))
        multi_count = len(valid_groups_by_room.get(room_name, []))
        print(f"{room_name} | {spawn_count} | {single_count} | {multi_count}")
    print("")
    print("Near-miss diagnostics")
    for room_name in room_names:
        stats = room_stats.get(room_name, {})
        print(
            f"{room_name}: valid_singles={stats.get('valid_single_pairs', 0)} "
            f"attempted_two_human_pairs={stats.get('attempted_two_human_pairs', 0)} "
            f"valid_group_count_by_human_count={stats.get('valid_group_count_by_human_count', {})} "
            f"max_min_distance={stats.get('max_min_distance_m')} "
            f"median_min_distance={stats.get('median_min_distance_m')} "
            f"required_threshold={stats.get('required_threshold_m')}"
        )
        near_misses = failed_near_misses_by_room.get(room_name, [])[:10]
        for row in near_misses:
            print(
                f"  A=({row['human_a']['spawn_index']},{row['human_a']['motion_id']}) "
                f"B=({row['human_b']['spawn_index']},{row['human_b']['motion_id']}) "
                f"min_d={row['min_interhuman_distance_m']} "
                f"root_xy_d={row.get('min_interhuman_root_xy_distance_m')} "
                f"capsule_d={row.get('min_interhuman_capsule_distance_m')} "
                f"clearance={row.get('capsule_clearance_m')} "
                f"frame={row['min_interhuman_distance_frame_index']} "
                f"gap={row['distance_gap_m']}"
            )


def _load_valid_pairs_by_room(path, key_name):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    result = {}
    for room_entry in payload.get("rooms", []):
        room = room_entry.get("room", {}) or {}
        room_name = room.get("name")
        if room_name is None:
            continue
        result[room_name] = list(room_entry.get(key_name, []))
    return payload, result


def _spawn_pose_lookup(metadata):
    return {
        int(index): spawn_pose
        for index, spawn_pose in enumerate(metadata.get("spawn_poses", []))
    }


def _human_entry_from_spawn_pose(spawn_pose_index, motion_id, metadata_spawn_pose):
    return {
        "spawn_pose_index": int(spawn_pose_index),
        "motion_id": motion_id,
        "position_xyz_m": list(metadata_spawn_pose.get("position_xyz", [])),
        "yaw_rad": metadata_spawn_pose.get("yaw"),
        "activity_hint": metadata_spawn_pose.get("activity_hint"),
        "target_object": metadata_spawn_pose.get("target_object"),
        "room": metadata_spawn_pose.get("room"),
        "pose_type": metadata_spawn_pose.get("pose_type"),
        "source": metadata_spawn_pose.get("source"),
        "support_surface": metadata_spawn_pose.get("support_surface"),
    }


def _point_to_boundary_clearance_m(room_boundary, point_xy, radius_m):
    if isinstance(room_boundary, (list, tuple)):
        polygon_points = list(room_boundary)
    elif room_boundary is not None:
        try:
            polygon_points = list(room_boundary.exterior.coords)
        except Exception:
            polygon_points = []
    else:
        polygon_points = []
    if len(polygon_points) < 3:
        return None
    return _point_polygon_clearance_xy(point_xy, polygon_points, radius_m=radius_m)


def _motion_payload_cache_from_manifest(
    manifest,
    output_dir,
    npz_root=DEFAULT_BEDLAM_NPZ_ROOT,
    npz_trans_ground_axes=DEFAULT_NPZ_TRANS_GROUND_AXES,
):
    motion_ids = sorted(
        {
            _normalize_motion_id(human.get("motion_id"))
            for miniscene in manifest.get("miniscenes", [])
            for human in miniscene.get("humans", [])
            if human.get("motion_id") is not None
        }
    )
    motion_root_dir = Path(output_dir) / "_audit_motion_roots"
    motion_root_dir.mkdir(parents=True, exist_ok=True)
    payload_by_motion_id = {}
    missing_motion_ids = []
    source_paths = {}
    root_cache_diagnostics = []
    for motion_id in motion_ids:
        motion_root_path = motion_root_dir / f"{motion_id}_root_trajectory.json"
        npz_path = Path(npz_root) / f"{motion_id}.npz"
        if not npz_path.is_file():
            missing_motion_ids.append(motion_id)
            continue
        root_cache_hit, reexport_reason, cache_metadata = _root_cache_validation(
            motion_id,
            motion_root_path,
            npz_path,
            npz_trans_ground_axes,
        )
        if not root_cache_hit:
            export_motion_root_from_npz(
                motion_id,
                motion_root_path,
                npz_root=npz_root,
                npz_trans_ground_axes=npz_trans_ground_axes,
            )
        root_cache_diagnostics.append(
            {
                "motion_id": motion_id,
                "root_cache_hit": bool(root_cache_hit),
                "root_cache_reexported": not bool(root_cache_hit),
                "root_cache_reexport_reason": reexport_reason,
                **cache_metadata,
                "output_json": str(motion_root_path),
            }
        )
        payload = _load_motion_root_json(motion_root_path)
        normalized_motion_id = _normalize_motion_id(
            _motion_id_from_payload(payload, fallback_path=motion_root_path)
        )
        payload["_proxy_playback"] = {"frame_start": manifest.get("frame_start", 0), "frame_end": manifest.get("frame_end", 149), "motion_loop_mode": manifest.get("motion_loop_mode", "pingpong")}
        payload_by_motion_id[normalized_motion_id] = payload
        source_paths[normalized_motion_id] = str(motion_root_path)
    return payload_by_motion_id, {
        "motion_root_dir": str(motion_root_dir),
        "resolved_motion_id_count": len(payload_by_motion_id),
        "resolved_motion_ids": sorted(payload_by_motion_id.keys()),
        "missing_motion_ids": sorted(missing_motion_ids),
        "source_paths": source_paths,
        "npz_root": str(npz_root),
        "npz_trans_ground_axes": str(npz_trans_ground_axes),
        "root_export_schema_version": int(ROOT_EXPORT_SCHEMA_VERSION),
        "root_cache_diagnostics": root_cache_diagnostics,
    }


def _audit_human_scene_collision(
    metadata,
    spawn_lookup,
    human_entry,
    motion_root_payload,
    radius_m,
    sample_stride=1,
    capsule_height_m=CAPSULE_HEIGHT_M,
    min_required_wall_clearance_m=MIN_HUMAN_WALL_CLEARANCE_M,
    min_required_obstacle_clearance_m=MIN_HUMAN_OBSTACLE_CLEARANCE_M,
    bounds_xy_half_extent_m=HUMAN_BOUNDS_XY_HALF_EXTENT_M,
    bounds_z_min_m=HUMAN_BOUNDS_Z_MIN_M,
    bounds_z_max_m=HUMAN_BOUNDS_Z_MAX_M,
):
    spawn_pose_index = int(human_entry["spawn_pose_index"])
    spawn_pose = spawn_lookup[spawn_pose_index]
    room_name = spawn_pose.get("room")
    room_record = _find_room(metadata, room_name)
    room_boundary_points = (
        _xy_polygon_points(room_record, "floor_polygon_world_xy")
        if room_record is not None
        else []
    )
    if room_record is None or len(room_boundary_points) < 3:
        return {
            "human_index": None,
            "spawn_pose_index": spawn_pose_index,
            "motion_id": _normalize_motion_id(human_entry.get("motion_id")),
            "room": room_name,
            "audit_success": False,
            "invalid_reason": "missing_room_polygon",
        }

    obstacles = _find_room_obstacles(metadata, room_name)
    support_surface = spawn_pose.get("support_surface") or {}
    support_surface_name = (
        support_surface.get("object_name")
        if str(support_surface.get("type") or "") == "rug"
        else None
    )
    spawn_xy = (
        float(spawn_pose["position_xyz"][0]),
        float(spawn_pose["position_xyz"][1]),
    )
    spawn_yaw = float(spawn_pose.get("yaw") or 0.0)
    points_xy, transformed_frames = _transform_motion_root_to_spawn(
        motion_root_payload,
        spawn_xy,
        spawn_yaw,
    )
    support_surface_stay_on_report = _support_surface_stay_on_report(
        spawn_pose,
        transformed_frames,
    )
    sample_stride = max(1, int(sample_stride))
    collision_frame_indices = []
    out_of_room_frame_indices = []
    collision_object_labels = set()
    collision_object_types = set()
    min_clearance_to_obstacle_m = None
    min_clearance_to_wall_m = None
    per_frame_rows = []
    wall_frame_clearances = []
    obstacle_frame_clearances = []

    for frame in transformed_frames[::sample_stride]:
        frame_index = int(frame["frame_index"])
        point_xy = (float(frame["world_x_m"]), float(frame["world_y_m"]))
        frame_z = float(spawn_pose["position_xyz"][2]) + float(frame.get("world_z_m", 0.0))
        wall_clearance_m = _point_to_boundary_clearance_m(room_boundary_points, point_xy, radius_m)
        bounds_wall_clearance_m = None
        bounds_outside_corners = []
        if float(bounds_xy_half_extent_m) > 0.0:
            bounds_wall_clearance_m, bounds_outside_corners, _bounds_corners = _bounds_square_clearance_to_room_m(
                room_boundary_points,
                point_xy,
                bounds_xy_half_extent_m,
            )
            if bounds_wall_clearance_m is not None:
                wall_clearance_m = (
                    bounds_wall_clearance_m
                    if wall_clearance_m is None
                    else min(wall_clearance_m, bounds_wall_clearance_m)
                )
        if wall_clearance_m is not None:
            min_clearance_to_wall_m = (
                wall_clearance_m
                if min_clearance_to_wall_m is None
                else min(min_clearance_to_wall_m, wall_clearance_m)
            )
        wall_frame_clearances.append((frame_index, wall_clearance_m))
        inside_room = wall_clearance_m is not None and wall_clearance_m >= 0.0
        if (not inside_room) or bounds_outside_corners:
            out_of_room_frame_indices.append(frame_index)

        frame_collision_labels = []
        frame_collision_types = []
        frame_min_obstacle_clearance_m = None
        if float(bounds_xy_half_extent_m) > 0.0:
            bounds_obstacle_clearance_m, bounds_collision_labels, bounds_collision_types = _bounds_square_clearance_to_obstacles_m(
                obstacles,
                point_xy,
                bounds_xy_half_extent_m,
                z_min_m=frame_z + float(bounds_z_min_m),
                z_max_m=frame_z + float(bounds_z_max_m),
                support_surface_name=support_surface_name,
            )
            if bounds_obstacle_clearance_m is not None:
                frame_min_obstacle_clearance_m = bounds_obstacle_clearance_m
                min_clearance_to_obstacle_m = (
                    bounds_obstacle_clearance_m
                    if min_clearance_to_obstacle_m is None
                    else min(min_clearance_to_obstacle_m, bounds_obstacle_clearance_m)
                )
                obstacle_frame_clearances.append((frame_index, bounds_obstacle_clearance_m))
            if bounds_collision_labels:
                frame_collision_labels.extend(bounds_collision_labels)
                frame_collision_types.extend(bounds_collision_types)
                collision_object_labels.update(bounds_collision_labels)
                collision_object_types.update(bounds_collision_types)
        for obstacle in obstacles:
            if support_surface_name and obstacle.get("object_name") == support_surface_name:
                continue
            polygon_points = _xy_polygon_points(obstacle, "footprint_world_xy")
            if len(polygon_points) < 3:
                continue
            z_min = obstacle.get("z_min")
            z_max = obstacle.get("z_max")
            if z_min is not None and z_max is not None:
                z_min = float(z_min)
                z_max = float(z_max)
                if z_max < frame_z or z_min > (frame_z + float(capsule_height_m)):
                    continue
            boundary_distance = _point_polygon_boundary_distance_xy(point_xy, polygon_points)
            if boundary_distance is None:
                continue
            distance_m = 0.0 if _point_in_polygon_xy(point_xy, polygon_points) else float(boundary_distance)
            clearance_m = float(distance_m - float(radius_m))
            frame_min_obstacle_clearance_m = (
                clearance_m
                if frame_min_obstacle_clearance_m is None
                else min(frame_min_obstacle_clearance_m, clearance_m)
            )
            min_clearance_to_obstacle_m = (
                clearance_m
                if min_clearance_to_obstacle_m is None
                else min(min_clearance_to_obstacle_m, clearance_m)
            )
            obstacle_frame_clearances.append((frame_index, clearance_m))
            if clearance_m <= 0.0:
                label = str(obstacle.get("object_name"))
                category = str(obstacle.get("category_hint"))
                frame_collision_labels.append(label)
                frame_collision_types.append(category)
                collision_object_labels.add(label)
                collision_object_types.add(category)
        if frame_collision_labels:
            collision_frame_indices.append(frame_index)
        per_frame_rows.append(
            {
                "frame_index": frame_index,
                "inside_room": bool(inside_room),
                "wall_clearance_m": wall_clearance_m,
                "obstacle_clearance_m": frame_min_obstacle_clearance_m,
                "bounds_xy_half_extent_m": float(bounds_xy_half_extent_m),
                "bounds_outside_corners": bounds_outside_corners,
                "collision_object_labels": frame_collision_labels,
                "collision_object_types": frame_collision_types,
            }
        )

    clearance_summary = _clearance_rejection_summary(
        min_clearance_to_wall_m,
        min_clearance_to_obstacle_m,
        wall_frame_clearances,
        obstacle_frame_clearances,
        min_required_wall_clearance_m=min_required_wall_clearance_m,
        min_required_obstacle_clearance_m=min_required_obstacle_clearance_m,
    )
    human_scene_collision_detected = bool(
        collision_frame_indices
        or out_of_room_frame_indices
        or (
            support_surface_stay_on_report is not None
            and not bool(support_surface_stay_on_report.get("valid", False))
        )
        or clearance_summary["rejected_by_wall_clearance"]
        or clearance_summary["rejected_by_obstacle_clearance"]
    )
    return {
        "human_index": None,
        "spawn_pose_index": spawn_pose_index,
        "motion_id": _normalize_motion_id(human_entry.get("motion_id")),
        "room": room_name,
        "audit_success": True,
        "human_scene_collision_detected": human_scene_collision_detected,
        "collision_frame_indices": sorted(set(collision_frame_indices)),
        "collision_human_indices": [],
        "collision_object_labels": sorted(collision_object_labels),
        "collision_object_types": sorted(collision_object_types),
        "out_of_room_frame_indices": sorted(set(out_of_room_frame_indices)),
        "min_clearance_to_obstacle_m": min_clearance_to_obstacle_m,
        "min_clearance_to_wall_m": min_clearance_to_wall_m,
        "sample_stride": sample_stride,
        "sampled_frame_count": len(per_frame_rows),
        "human_bounds_xy_half_extent_m": float(bounds_xy_half_extent_m),
        "human_bounds_z_min_m": float(bounds_z_min_m),
        "human_bounds_z_max_m": float(bounds_z_max_m),
        "support_surface_stay_on_report": support_surface_stay_on_report,
        "per_frame_rows": per_frame_rows,
        **clearance_summary,
    }


def _audit_single_pair_row(
    metadata,
    row,
    geometry_entry,
    radius_m,
    sample_stride=1,
    capsule_height_m=CAPSULE_HEIGHT_M,
    min_required_wall_clearance_m=MIN_HUMAN_WALL_CLEARANCE_M,
    min_required_obstacle_clearance_m=MIN_HUMAN_OBSTACLE_CLEARANCE_M,
    bounds_xy_half_extent_m=HUMAN_BOUNDS_XY_HALF_EXTENT_M,
    bounds_z_min_m=HUMAN_BOUNDS_Z_MIN_M,
    bounds_z_max_m=HUMAN_BOUNDS_Z_MAX_M,
):
    spawn_pose = (row.get("spawn_pose") or {})
    room_name = row.get("room")
    room_record = _find_room(metadata, room_name)
    room_boundary_points = (
        _xy_polygon_points(room_record, "floor_polygon_world_xy")
        if room_record is not None
        else []
    )
    if room_record is None or len(room_boundary_points) < 3:
        return {
            "audit_success": False,
            "invalid_reason": "missing_room_polygon",
            "human_scene_collision_detected": True,
        }
    obstacles = _find_room_obstacles(metadata, room_name)
    transformed_frames = list((geometry_entry or {}).get("transformed_frames", []))
    sample_stride = max(1, int(sample_stride))
    base_z = float((spawn_pose.get("position_xyz") or [0.0, 0.0, 0.0])[2])
    support_surface = spawn_pose.get("support_surface") or {}
    support_surface_name = (
        support_surface.get("object_name")
        if str(support_surface.get("type") or "") == "rug"
        else None
    )
    collision_frame_indices = []
    out_of_room_frame_indices = []
    collision_object_labels = set()
    collision_object_types = set()
    min_clearance_to_obstacle_m = None
    min_clearance_to_wall_m = None
    wall_frame_clearances = []
    obstacle_frame_clearances = []

    for frame in transformed_frames[::sample_stride]:
        frame_index = int(frame["frame_index"])
        point_xy = (float(frame["world_x_m"]), float(frame["world_y_m"]))
        wall_clearance_m = _point_to_boundary_clearance_m(room_boundary_points, point_xy, radius_m)
        bounds_outside_corners = []
        if float(bounds_xy_half_extent_m) > 0.0:
            bounds_wall_clearance_m, bounds_outside_corners, _bounds_corners = _bounds_square_clearance_to_room_m(
                room_boundary_points,
                point_xy,
                bounds_xy_half_extent_m,
            )
            if bounds_wall_clearance_m is not None:
                wall_clearance_m = (
                    bounds_wall_clearance_m
                    if wall_clearance_m is None
                    else min(wall_clearance_m, bounds_wall_clearance_m)
                )
        if wall_clearance_m is not None:
            min_clearance_to_wall_m = (
                wall_clearance_m
                if min_clearance_to_wall_m is None
                else min(min_clearance_to_wall_m, wall_clearance_m)
            )
        wall_frame_clearances.append((frame_index, wall_clearance_m))
        if wall_clearance_m is None or wall_clearance_m < 0.0 or bounds_outside_corners:
            out_of_room_frame_indices.append(frame_index)
        frame_z = base_z + float(frame.get("world_z_m", 0.0))
        frame_had_collision = False
        if float(bounds_xy_half_extent_m) > 0.0:
            bounds_obstacle_clearance_m, bounds_collision_labels, bounds_collision_types = _bounds_square_clearance_to_obstacles_m(
                obstacles,
                point_xy,
                bounds_xy_half_extent_m,
                z_min_m=frame_z + float(bounds_z_min_m),
                z_max_m=frame_z + float(bounds_z_max_m),
                support_surface_name=support_surface_name,
            )
            if bounds_obstacle_clearance_m is not None:
                min_clearance_to_obstacle_m = (
                    bounds_obstacle_clearance_m
                    if min_clearance_to_obstacle_m is None
                    else min(min_clearance_to_obstacle_m, bounds_obstacle_clearance_m)
                )
                obstacle_frame_clearances.append((frame_index, bounds_obstacle_clearance_m))
            if bounds_collision_labels:
                frame_had_collision = True
                collision_object_labels.update(bounds_collision_labels)
                collision_object_types.update(bounds_collision_types)
        for obstacle in obstacles:
            if support_surface_name and obstacle.get("object_name") == support_surface_name:
                continue
            polygon_points = _xy_polygon_points(obstacle, "footprint_world_xy")
            if len(polygon_points) < 3:
                continue
            z_min = obstacle.get("z_min")
            z_max = obstacle.get("z_max")
            if z_min is not None and z_max is not None:
                z_min = float(z_min)
                z_max = float(z_max)
                if z_max < frame_z or z_min > (frame_z + float(capsule_height_m)):
                    continue
            boundary_distance = _point_polygon_boundary_distance_xy(point_xy, polygon_points)
            if boundary_distance is None:
                continue
            distance_m = 0.0 if _point_in_polygon_xy(point_xy, polygon_points) else float(boundary_distance)
            clearance_m = float(distance_m - float(radius_m))
            min_clearance_to_obstacle_m = (
                clearance_m
                if min_clearance_to_obstacle_m is None
                else min(min_clearance_to_obstacle_m, clearance_m)
            )
            obstacle_frame_clearances.append((frame_index, clearance_m))
            if clearance_m <= 0.0:
                frame_had_collision = True
                collision_object_labels.add(str(obstacle.get("object_name")))
                collision_object_types.add(str(obstacle.get("category_hint")))
        if frame_had_collision:
            collision_frame_indices.append(frame_index)

    clearance_summary = _clearance_rejection_summary(
        min_clearance_to_wall_m,
        min_clearance_to_obstacle_m,
        wall_frame_clearances,
        obstacle_frame_clearances,
        min_required_wall_clearance_m=min_required_wall_clearance_m,
        min_required_obstacle_clearance_m=min_required_obstacle_clearance_m,
    )
    return {
        "audit_success": True,
        "human_scene_collision_detected": bool(
            collision_frame_indices
            or out_of_room_frame_indices
            or clearance_summary["rejected_by_wall_clearance"]
            or clearance_summary["rejected_by_obstacle_clearance"]
        ),
        "collision_frame_indices": sorted(set(collision_frame_indices)),
        "collision_object_labels": sorted(collision_object_labels),
        "collision_object_types": sorted(collision_object_types),
        "out_of_room_frame_indices": sorted(set(out_of_room_frame_indices)),
        "min_clearance_to_obstacle_m": min_clearance_to_obstacle_m,
        "min_clearance_to_wall_m": min_clearance_to_wall_m,
        "human_collision_radius_m": float(radius_m),
        "human_collision_sample_stride": int(sample_stride),
        "human_bounds_xy_half_extent_m": float(bounds_xy_half_extent_m),
        "human_bounds_z_min_m": float(bounds_z_min_m),
        "human_bounds_z_max_m": float(bounds_z_max_m),
        "frame_count": len(transformed_frames),
        **clearance_summary,
    }


def _filter_valid_pairs_by_human_scene_collision(
    metadata,
    all_results,
    valid_by_room,
    geometry_cache,
    radius_m,
    sample_stride=1,
    reject_human_scene_collisions=True,
    min_required_wall_clearance_m=MIN_HUMAN_WALL_CLEARANCE_M,
    min_required_obstacle_clearance_m=MIN_HUMAN_OBSTACLE_CLEARANCE_M,
    bounds_xy_half_extent_m=HUMAN_BOUNDS_XY_HALF_EXTENT_M,
    bounds_z_min_m=HUMAN_BOUNDS_Z_MIN_M,
    bounds_z_max_m=HUMAN_BOUNDS_Z_MAX_M,
):
    audited_rows = []
    filtered_valid_by_room = defaultdict(list)
    filtered_geometry_cache = {}
    rejected_by_room = Counter()
    rejected_object_types = Counter()
    kept_by_room = Counter()
    rejected_by_wall_clearance = Counter()
    rejected_by_obstacle_clearance = Counter()
    progress_every = 100
    total_rows = len(all_results)
    input_pass_rows = sum(1 for row in all_results if bool(row.get("pass")))

    print(
        "BEDLAM360 planner progress: scene-collision audit start "
        f"total_candidate_rows={total_rows} "
        f"input_pass_rows={input_pass_rows} "
        f"pre_collision_valid_single_pairs={sum(len(rows) for rows in valid_by_room.values())}",
        flush=True,
    )
    for row_index, row in enumerate(all_results, start=1):
        audited_row = dict(row)
        geometry_entry = geometry_cache.get(row["pair_key"])
        if geometry_entry is None:
            audit = {
                "audit_success": False,
                "invalid_reason": "missing_geometry_cache_entry",
                "human_scene_collision_detected": True,
            }
        else:
            audit = _audit_single_pair_row(
                metadata,
                row,
                geometry_entry,
                radius_m=radius_m,
                sample_stride=sample_stride,
                min_required_wall_clearance_m=min_required_wall_clearance_m,
                min_required_obstacle_clearance_m=min_required_obstacle_clearance_m,
                bounds_xy_half_extent_m=bounds_xy_half_extent_m,
                bounds_z_min_m=bounds_z_min_m,
                bounds_z_max_m=bounds_z_max_m,
            )
        audited_row["human_scene_collision_audit"] = audit
        audited_row["human_scene_collision_detected"] = bool(
            audit.get("human_scene_collision_detected", False)
        )
        audited_rows.append(audited_row)
        if row_index == total_rows or row_index % progress_every == 0:
            print(
                "BEDLAM360 planner progress: scene-collision audit "
                f"rows={row_index}/{total_rows} "
                f"kept_valid_single_pairs={sum(kept_by_room.values())} "
                f"rejected_scene_collision={sum(rejected_by_room.values())} "
                f"rejected_wall={sum(rejected_by_wall_clearance.values())} "
                f"rejected_obstacle={sum(rejected_by_obstacle_clearance.values())}",
                flush=True,
            )
        if not bool(row.get("pass")):
            continue
        if bool(audit.get("human_scene_collision_detected")) and bool(reject_human_scene_collisions):
            rejected_by_room[row["room"]] += 1
            rejected_object_types.update(audit.get("collision_object_types", []))
            if bool(audit.get("rejected_by_wall_clearance")):
                rejected_by_wall_clearance[row["room"]] += 1
            if bool(audit.get("rejected_by_obstacle_clearance")):
                rejected_by_obstacle_clearance[row["room"]] += 1
            continue
        filtered_valid_by_room[row["room"]].append(audited_row)
        kept_by_room[row["room"]] += 1
        if geometry_entry is not None:
            filtered_geometry_cache[row["pair_key"]] = geometry_entry

    print(
        "BEDLAM360 planner progress: scene-collision audit done "
        f"rows={total_rows}/{total_rows} "
        f"kept_valid_single_pairs={sum(kept_by_room.values())} "
        f"rejected_scene_collision={sum(rejected_by_room.values())} "
        f"rejected_wall={sum(rejected_by_wall_clearance.values())} "
        f"rejected_obstacle={sum(rejected_by_obstacle_clearance.values())}",
        flush=True,
    )

    report = {
        "placement_attempt_count": len(all_results),
        "valid_single_pairs_before_scene_collision_filter": int(
            sum(len(rows) for rows in valid_by_room.values())
        ),
        "valid_single_pairs_after_scene_collision_filter": int(
            sum(len(rows) for rows in filtered_valid_by_room.values())
        ),
        "rejected_by_scene_collision": int(sum(rejected_by_room.values())),
        "rejected_by_wall_clearance": int(sum(rejected_by_wall_clearance.values())),
        "rejected_by_obstacle_clearance": int(sum(rejected_by_obstacle_clearance.values())),
        "reject_human_scene_collisions": bool(reject_human_scene_collisions),
        "human_collision_radius_m": float(radius_m),
        "human_collision_sample_stride": int(sample_stride),
        "min_required_wall_clearance_m": float(min_required_wall_clearance_m),
        "min_required_obstacle_clearance_m": float(min_required_obstacle_clearance_m),
        "human_bounds_xy_half_extent_m": float(bounds_xy_half_extent_m),
        "human_bounds_z_min_m": float(bounds_z_min_m),
        "human_bounds_z_max_m": float(bounds_z_max_m),
        "valid_candidates_per_room": dict(sorted(kept_by_room.items())),
        "rejected_candidates_per_room": dict(sorted(rejected_by_room.items())),
        "rejected_by_wall_clearance_per_room": dict(sorted(rejected_by_wall_clearance.items())),
        "rejected_by_obstacle_clearance_per_room": dict(sorted(rejected_by_obstacle_clearance.items())),
        "rejected_obstacle_type_counts": dict(sorted(rejected_object_types.items())),
        "audited_results": audited_rows,
    }
    return dict(filtered_valid_by_room), filtered_geometry_cache, report


def _audit_manifest_human_scene_collisions(
    metadata,
    manifest,
    output_dir,
    radius_m,
    sample_stride=1,
    reject_human_scene_collisions=True,
    npz_root=DEFAULT_BEDLAM_NPZ_ROOT,
    npz_trans_ground_axes=DEFAULT_NPZ_TRANS_GROUND_AXES,
    min_required_wall_clearance_m=MIN_HUMAN_WALL_CLEARANCE_M,
    min_required_obstacle_clearance_m=MIN_HUMAN_OBSTACLE_CLEARANCE_M,
    bounds_xy_half_extent_m=HUMAN_BOUNDS_XY_HALF_EXTENT_M,
    bounds_z_min_m=HUMAN_BOUNDS_Z_MIN_M,
    bounds_z_max_m=HUMAN_BOUNDS_Z_MAX_M,
):
    output_dir = Path(output_dir)
    spawn_lookup = _spawn_pose_lookup(metadata)
    payload_by_motion_id, motion_payload_report = _motion_payload_cache_from_manifest(
        manifest,
        output_dir=output_dir,
        npz_root=npz_root,
        npz_trans_ground_axes=npz_trans_ground_axes,
    )
    audited_miniscenes = []
    scene_rows = []
    room_collision_counts = Counter()
    obstacle_type_counts = Counter()
    human_count_collision_counts = Counter()
    wall_clearance_rejection_count = 0
    obstacle_clearance_rejection_count = 0

    for miniscene in manifest.get("miniscenes", []):
        scene = dict(miniscene)
        human_audits = []
        all_collision_frames = set()
        collision_human_indices = set()
        collision_object_labels = set()
        collision_object_types = set()
        out_of_room_frames = set()
        min_clearance_to_obstacle_m = None
        min_clearance_to_wall_m = None
        audit_errors = []
        for human_index, human in enumerate(scene.get("humans", [])):
            motion_id = _normalize_motion_id(human.get("motion_id"))
            payload = payload_by_motion_id.get(motion_id)
            if payload is None:
                human_audit = {
                    "human_index": int(human_index),
                    "spawn_pose_index": int(human["spawn_pose_index"]),
                    "motion_id": motion_id,
                    "room": human.get("room"),
                    "audit_success": False,
                    "invalid_reason": "missing_motion_root_payload",
                }
                audit_errors.append(human_audit["invalid_reason"])
            else:
                human_audit = _audit_human_scene_collision(
                    metadata,
                    spawn_lookup,
                    human,
                    payload,
                    radius_m=radius_m,
                    sample_stride=sample_stride,
                    min_required_wall_clearance_m=min_required_wall_clearance_m,
                    min_required_obstacle_clearance_m=min_required_obstacle_clearance_m,
                    bounds_xy_half_extent_m=bounds_xy_half_extent_m,
                    bounds_z_min_m=bounds_z_min_m,
                    bounds_z_max_m=bounds_z_max_m,
                )
                human_audit["human_index"] = int(human_index)
            human_audits.append(human_audit)
            if not human_audit.get("audit_success", False):
                continue
            if bool(human_audit.get("human_scene_collision_detected")):
                collision_human_indices.add(int(human_index))
                all_collision_frames.update(human_audit.get("collision_frame_indices", []))
                all_collision_frames.update(human_audit.get("out_of_room_frame_indices", []))
                all_collision_frames.update(human_audit.get("clearance_rejection_frame_indices", []))
                out_of_room_frames.update(human_audit.get("out_of_room_frame_indices", []))
                collision_object_labels.update(human_audit.get("collision_object_labels", []))
                collision_object_types.update(human_audit.get("collision_object_types", []))
            if bool(human_audit.get("rejected_by_wall_clearance")):
                wall_clearance_rejection_count += 1
            if bool(human_audit.get("rejected_by_obstacle_clearance")):
                obstacle_clearance_rejection_count += 1
            obstacle_clearance = human_audit.get("min_clearance_to_obstacle_m")
            if obstacle_clearance is not None:
                min_clearance_to_obstacle_m = (
                    obstacle_clearance
                    if min_clearance_to_obstacle_m is None
                    else min(min_clearance_to_obstacle_m, obstacle_clearance)
                )
            wall_clearance = human_audit.get("min_clearance_to_wall_m")
            if wall_clearance is not None:
                min_clearance_to_wall_m = (
                    wall_clearance
                    if min_clearance_to_wall_m is None
                    else min(min_clearance_to_wall_m, wall_clearance)
                )

        scene_collision_detected = bool(collision_human_indices) or bool(audit_errors)
        validation_summary = dict(scene.get("validation_summary") or {})
        validation_summary.update(
            {
                "scene_collision_pass": not bool(scene_collision_detected),
                "human_scene_collision_detected": bool(scene_collision_detected),
                "collision_frame_indices": sorted(all_collision_frames),
                "collision_human_indices": sorted(collision_human_indices),
                "collision_object_labels": sorted(collision_object_labels),
                "collision_object_types": sorted(collision_object_types),
                "out_of_room_frame_indices": sorted(out_of_room_frames),
                "min_clearance_to_obstacle_m": min_clearance_to_obstacle_m,
                "min_clearance_to_wall_m": min_clearance_to_wall_m,
                "human_collision_radius_m": float(radius_m),
                "human_collision_sample_stride": int(sample_stride),
                "human_bounds_xy_half_extent_m": float(bounds_xy_half_extent_m),
                "human_bounds_z_min_m": float(bounds_z_min_m),
                "human_bounds_z_max_m": float(bounds_z_max_m),
                "rejected_by_wall_clearance": any(
                    bool(human_audit.get("rejected_by_wall_clearance")) for human_audit in human_audits
                ),
                "rejected_by_obstacle_clearance": any(
                    bool(human_audit.get("rejected_by_obstacle_clearance")) for human_audit in human_audits
                ),
                "min_required_wall_clearance_m": float(min_required_wall_clearance_m),
                "min_required_obstacle_clearance_m": float(min_required_obstacle_clearance_m),
                "clearance_rejection_frame_indices": sorted(
                    {
                        frame_index
                        for human_audit in human_audits
                        for frame_index in human_audit.get("clearance_rejection_frame_indices", [])
                    }
                ),
                "human_scene_collision_audit_errors": audit_errors,
            }
        )
        scene["validation_summary"] = validation_summary
        scene["human_scene_collision_detected"] = bool(scene_collision_detected)
        scene["human_scene_collision_audit"] = {
            "per_human": human_audits,
            "collision_frame_indices": sorted(all_collision_frames),
            "collision_human_indices": sorted(collision_human_indices),
            "collision_object_labels": sorted(collision_object_labels),
            "collision_object_types": sorted(collision_object_types),
            "out_of_room_frame_indices": sorted(out_of_room_frames),
            "min_clearance_to_obstacle_m": min_clearance_to_obstacle_m,
            "min_clearance_to_wall_m": min_clearance_to_wall_m,
            "human_collision_radius_m": float(radius_m),
            "human_collision_sample_stride": int(sample_stride),
            "human_bounds_xy_half_extent_m": float(bounds_xy_half_extent_m),
            "human_bounds_z_min_m": float(bounds_z_min_m),
            "human_bounds_z_max_m": float(bounds_z_max_m),
            "rejected_by_wall_clearance": any(
                bool(human_audit.get("rejected_by_wall_clearance")) for human_audit in human_audits
            ),
            "rejected_by_obstacle_clearance": any(
                bool(human_audit.get("rejected_by_obstacle_clearance")) for human_audit in human_audits
            ),
            "min_required_wall_clearance_m": float(min_required_wall_clearance_m),
            "min_required_obstacle_clearance_m": float(min_required_obstacle_clearance_m),
            "clearance_rejection_frame_indices": sorted(
                {
                    frame_index
                    for human_audit in human_audits
                    for frame_index in human_audit.get("clearance_rejection_frame_indices", [])
                }
            ),
            "audit_errors": audit_errors,
        }
        scene["clip_valid_for_image_benchmark"] = not bool(scene_collision_detected)
        scene["invalid_reason"] = "human_scene_collision" if scene_collision_detected else None

        if scene_collision_detected:
            room_collision_counts[str(scene.get("room"))] += 1
            human_count_collision_counts[int(scene.get("human_count", len(scene.get("humans", []))))] += 1
            obstacle_type_counts.update(sorted(collision_object_types))

        scene_rows.append(
            {
                "miniscene_id": scene.get("miniscene_id"),
                "room": scene.get("room"),
                "human_count": int(scene.get("human_count", len(scene.get("humans", [])))),
                "human_scene_collision_detected": bool(scene_collision_detected),
                "collision_frame_indices": sorted(all_collision_frames),
                "collision_human_indices": sorted(collision_human_indices),
                "collision_object_labels": sorted(collision_object_labels),
                "collision_object_types": sorted(collision_object_types),
                "out_of_room_frame_indices": sorted(out_of_room_frames),
                "min_clearance_to_obstacle_m": min_clearance_to_obstacle_m,
                "min_clearance_to_wall_m": min_clearance_to_wall_m,
                "rejected_by_wall_clearance": any(
                    bool(human_audit.get("rejected_by_wall_clearance")) for human_audit in human_audits
                ),
                "rejected_by_obstacle_clearance": any(
                    bool(human_audit.get("rejected_by_obstacle_clearance")) for human_audit in human_audits
                ),
                "clearance_rejection_frame_indices": sorted(
                    {
                        frame_index
                        for human_audit in human_audits
                        for frame_index in human_audit.get("clearance_rejection_frame_indices", [])
                    }
                ),
                "audit_errors": audit_errors,
            }
        )
        if (not reject_human_scene_collisions) or (not scene_collision_detected):
            audited_miniscenes.append(scene)

    audited_manifest = dict(manifest)
    audited_manifest["miniscenes"] = audited_miniscenes
    audited_manifest["total_selected_miniscenes"] = len(audited_miniscenes)
    audited_manifest["selected_single_human_count"] = sum(
        1 for scene in audited_miniscenes if int(scene.get("human_count", len(scene.get("humans", [])) or 1)) == 1
    )
    audited_manifest["selected_multi_human_count"] = sum(
        1 for scene in audited_miniscenes if int(scene.get("human_count", len(scene.get("humans", [])) or 0)) >= 2
    )
    selected_human_count_distribution = Counter(
        int(scene.get("human_count", len(scene.get("humans", [])) or 0))
        for scene in audited_miniscenes
        if int(scene.get("human_count", len(scene.get("humans", [])) or 0)) >= 2
    )
    audited_manifest["selected_human_count_distribution"] = dict(sorted(selected_human_count_distribution.items()))
    audited_manifest["selected_two_human_count"] = selected_human_count_distribution.get(2, 0)
    audited_manifest["selected_three_human_count"] = selected_human_count_distribution.get(3, 0)
    audited_manifest["selected_four_human_count"] = selected_human_count_distribution.get(4, 0)
    motion_usage_counts = Counter()
    identity_usage_counts = Counter()
    duplicate_motion_count = 0
    duplicate_identity_count = 0
    for scene in audited_miniscenes:
        if int(scene.get("human_count", len(scene.get("humans", [])) or 0)) >= 2:
            motion_ids = [_normalize_motion_id(human.get("motion_id")) for human in scene.get("humans", [])]
            identity_ids = [_motion_identity(human.get("motion_id")) for human in scene.get("humans", [])]
            if len(set(motion_ids)) != len(motion_ids):
                duplicate_motion_count += 1
            if len(set(identity_ids)) != len(identity_ids):
                duplicate_identity_count += 1
        for human in scene.get("humans", []):
            motion_usage_counts[_normalize_motion_id(human.get("motion_id"))] += 1
            identity_usage_counts[_motion_identity(human.get("motion_id"))] += 1
    audited_manifest["selected_motion_usage_counts"] = dict(sorted(motion_usage_counts.items()))
    audited_manifest["selected_identity_usage_counts"] = dict(sorted(identity_usage_counts.items()))
    audited_manifest["selected_multi_human_duplicate_motion_count"] = int(duplicate_motion_count)
    audited_manifest["selected_multi_human_duplicate_identity_count"] = int(duplicate_identity_count)
    selected_per_room = dict(audited_manifest.get("selected_per_room") or {})
    for room_name, row in selected_per_room.items():
        matching = [scene for scene in audited_miniscenes if scene.get("room") == room_name]
        row = dict(row)
        row["post_collision_filter_total"] = len(matching)
        row["post_collision_filter_human_count_distribution"] = dict(
            sorted(Counter(int(scene.get("human_count", len(scene.get("humans", [])))) for scene in matching).items())
        )
        selected_per_room[room_name] = row
    audited_manifest["selected_per_room"] = selected_per_room
    audited_manifest["rooms_without_renderable_miniscenes"] = sorted(
        room_name
        for room_name, row in selected_per_room.items()
        if int(row.get("post_collision_filter_total", 0)) == 0
    )
    audited_manifest["post_collision_filter_total_selected_miniscenes"] = len(audited_miniscenes)
    audited_manifest["human_scene_collision_reject_enabled"] = bool(reject_human_scene_collisions)
    audited_manifest["human_scene_collision_radius_m"] = float(radius_m)
    audited_manifest["human_scene_collision_sample_stride"] = int(sample_stride)
    audited_manifest["human_bounds_xy_half_extent_m"] = float(bounds_xy_half_extent_m)
    audited_manifest["human_bounds_z_min_m"] = float(bounds_z_min_m)
    audited_manifest["human_bounds_z_max_m"] = float(bounds_z_max_m)
    audited_manifest["min_required_wall_clearance_m"] = float(min_required_wall_clearance_m)
    audited_manifest["min_required_obstacle_clearance_m"] = float(min_required_obstacle_clearance_m)
    audited_manifest["human_scene_collision_rejected_count"] = int(
        len(manifest.get("miniscenes", [])) - len(audited_miniscenes)
    )

    report = {
        "scene_path": manifest.get("scene_path"),
        "motion_payload_report": motion_payload_report,
        "human_collision_radius_m": float(radius_m),
        "human_collision_sample_stride": int(sample_stride),
        "human_bounds_xy_half_extent_m": float(bounds_xy_half_extent_m),
        "human_bounds_z_min_m": float(bounds_z_min_m),
        "human_bounds_z_max_m": float(bounds_z_max_m),
        "min_required_wall_clearance_m": float(min_required_wall_clearance_m),
        "min_required_obstacle_clearance_m": float(min_required_obstacle_clearance_m),
        "reject_human_scene_collisions": bool(reject_human_scene_collisions),
        "total_miniscenes": len(manifest.get("miniscenes", [])),
        "kept_miniscenes": len(audited_miniscenes),
        "rejected_miniscenes": int(len(manifest.get("miniscenes", [])) - len(audited_miniscenes)),
        "colliding_miniscene_count": int(sum(1 for row in scene_rows if row["human_scene_collision_detected"])),
        "rejected_by_wall_clearance_count": int(wall_clearance_rejection_count),
        "rejected_by_obstacle_clearance_count": int(obstacle_clearance_rejection_count),
        "room_collision_counts": dict(sorted(room_collision_counts.items())),
        "obstacle_type_collision_counts": dict(sorted(obstacle_type_counts.items())),
        "human_count_collision_counts": dict(sorted(human_count_collision_counts.items())),
        "scene_rows": scene_rows,
    }
    return audited_manifest, report


def _audit_scenes_root_human_scene_collisions(
    scenes_root,
    radius_m,
    sample_stride=1,
    reject_human_scene_collisions=True,
    write_audited_manifests=False,
    npz_root=DEFAULT_BEDLAM_NPZ_ROOT,
    npz_trans_ground_axes=DEFAULT_NPZ_TRANS_GROUND_AXES,
    min_required_wall_clearance_m=MIN_HUMAN_WALL_CLEARANCE_M,
    min_required_obstacle_clearance_m=MIN_HUMAN_OBSTACLE_CLEARANCE_M,
    bounds_xy_half_extent_m=HUMAN_BOUNDS_XY_HALF_EXTENT_M,
    bounds_z_min_m=HUMAN_BOUNDS_Z_MIN_M,
    bounds_z_max_m=HUMAN_BOUNDS_Z_MAX_M,
):
    scenes_root = Path(scenes_root)
    scene_reports = []
    room_collision_counts = Counter()
    obstacle_type_collision_counts = Counter()
    human_count_collision_counts = Counter()
    for scene_root in sorted(path for path in scenes_root.iterdir() if path.is_dir()):
        metadata_path = scene_root / "scene_collision_metadata.json"
        manifest_path = scene_root / "miniscene_selection_v0" / "bedlam360_infinigen_miniscenes_starterpack_only.json"
        if not metadata_path.exists() or not manifest_path.exists():
            continue
        metadata = _load_metadata(metadata_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        audited_manifest, report = _audit_manifest_human_scene_collisions(
            metadata,
            manifest,
            output_dir=manifest_path.parent,
            radius_m=radius_m,
            sample_stride=sample_stride,
            reject_human_scene_collisions=reject_human_scene_collisions,
            npz_root=npz_root,
            npz_trans_ground_axes=npz_trans_ground_axes,
            min_required_wall_clearance_m=min_required_wall_clearance_m,
            min_required_obstacle_clearance_m=min_required_obstacle_clearance_m,
            bounds_xy_half_extent_m=bounds_xy_half_extent_m,
            bounds_z_min_m=bounds_z_min_m,
            bounds_z_max_m=bounds_z_max_m,
        )
        report["scene_root"] = str(scene_root)
        report["metadata_path"] = str(metadata_path)
        report["manifest_path"] = str(manifest_path)
        report["scene_name"] = scene_root.name
        scene_reports.append(report)
        room_collision_counts.update(report.get("room_collision_counts", {}))
        obstacle_type_collision_counts.update(report.get("obstacle_type_collision_counts", {}))
        human_count_collision_counts.update(report.get("human_count_collision_counts", {}))
        _write_json(manifest_path.parent / "human_scene_collision_audit_report.json", report)
        if write_audited_manifests:
            _write_json(manifest_path, audited_manifest)
    aggregate = {
        "scenes_root": str(scenes_root),
        "human_collision_radius_m": float(radius_m),
        "human_collision_sample_stride": int(sample_stride),
        "human_bounds_xy_half_extent_m": float(bounds_xy_half_extent_m),
        "human_bounds_z_min_m": float(bounds_z_min_m),
        "human_bounds_z_max_m": float(bounds_z_max_m),
        "min_required_wall_clearance_m": float(min_required_wall_clearance_m),
        "min_required_obstacle_clearance_m": float(min_required_obstacle_clearance_m),
        "reject_human_scene_collisions": bool(reject_human_scene_collisions),
        "write_audited_manifests": bool(write_audited_manifests),
        "scene_count": len(scene_reports),
        "colliding_miniscene_count": int(sum(report.get("colliding_miniscene_count", 0) for report in scene_reports)),
        "room_collision_counts": dict(sorted(room_collision_counts.items())),
        "obstacle_type_collision_counts": dict(sorted(obstacle_type_collision_counts.items())),
        "human_count_collision_counts": dict(sorted(human_count_collision_counts.items())),
        "scene_reports": scene_reports,
    }
    return aggregate


def _single_candidate_score(candidate, selected, spawn_lookup):
    row = candidate["row"]
    spawn_pose = spawn_lookup[row["spawn_index"]]
    used_xy = [scene["humans"][0]["position_xyz_m"][:2] for scene in selected]
    used_motions = {scene["humans"][0]["motion_id"] for scene in selected}
    used_activities = {scene["humans"][0]["activity_hint"] for scene in selected}
    used_sources = {scene["humans"][0]["source"] for scene in selected}
    score = 0.0
    if not used_xy or min(math.dist(spawn_pose["position_xyz"][:2], xy) for xy in used_xy) > 1e-6:
        score += 100.0
    if row["motion_id"] not in used_motions:
        score += 30.0
    if spawn_pose.get("activity_hint") not in used_activities:
        score += 10.0
    if spawn_pose.get("source") not in used_sources:
        score += 5.0
    score += 0.01 * float(row.get("trajectory_stats", {}).get("frame_count", 0))
    return score


def _candidate_tiebreak_value(candidate_key, selection_seed):
    rng = random.Random(f"{int(selection_seed)}::{candidate_key}")
    return rng.random()


def _interhuman_selection_bonus(group, interhuman_selection_weight=0.0, interhuman_selection_target_m=0.0):
    distance_m = group.get("min_interhuman_distance_m")
    if distance_m is None:
        return 0.0
    capped_distance_m = float(distance_m)
    if float(interhuman_selection_target_m) > 0.0:
        capped_distance_m = min(capped_distance_m, float(interhuman_selection_target_m))
    return float(interhuman_selection_weight) * capped_distance_m


def _rug_support_human_count(group):
    count = 0
    for human in group.get("humans", []):
        support = human.get("support_surface")
        if not isinstance(support, dict):
            support = (human.get("spawn_pose") or {}).get("support_surface") or {}
        if str(support.get("type") or "") == "rug":
            count += 1
    return count


def _rug_support_signatures_from_humans(humans):
    signatures = []
    for human in humans or []:
        support = human.get("support_surface")
        if not isinstance(support, dict):
            support = (human.get("spawn_pose") or {}).get("support_surface") or {}
        if str(support.get("type") or "") != "rug":
            continue
        # Reuse is capped per physical rug. Including the spawn and motion made
        # every placement unique, so the previous cap never actually fired.
        signatures.append(str(support.get("object_name")))
    return signatures


def _rug_support_signatures_from_group(group):
    return _rug_support_signatures_from_humans(group.get("humans", []))


def _human_spawn_xy(human):
    spawn_pose = human.get("spawn_pose") or {}
    position = spawn_pose.get("position_xyz") or human.get("position_xyz_m") or []
    if len(position) < 2:
        return None
    return (float(position[0]), float(position[1]))


def _group_min_spawn_xy_distance_m(group):
    points = [
        point
        for point in (_human_spawn_xy(human) for human in group.get("humans", []))
        if point is not None
    ]
    if len(points) < 2:
        return None
    return min(
        math.hypot(left[0] - right[0], left[1] - right[1])
        for left_index, left in enumerate(points)
        for right in points[left_index + 1:]
    )


def _filter_groups_by_min_spawn_distance(valid_groups_by_room, min_distance_m):
    threshold_m = max(0.0, float(min_distance_m or 0.0))
    if threshold_m <= 0.0:
        return valid_groups_by_room, {"enabled": False, "threshold_m": threshold_m}
    filtered = {}
    room_rows = {}
    for room_name, groups in valid_groups_by_room.items():
        kept = []
        rejected = []
        for group in groups:
            distance_m = _group_min_spawn_xy_distance_m(group)
            if distance_m is not None and distance_m < threshold_m:
                rejected.append(
                    {
                        "group_id": group.get("group_id"),
                        "human_count": len(group.get("humans", [])),
                        "min_spawn_distance_m": float(distance_m),
                    }
                )
                continue
            group["min_initial_spawn_distance_m"] = distance_m
            kept.append(group)
        filtered[room_name] = kept
        room_rows[room_name] = {
            "input_count": len(groups),
            "kept_count": len(kept),
            "rejected_count": len(rejected),
            "first_rejected": rejected[:20],
        }
    return filtered, {
        "enabled": True,
        "threshold_m": threshold_m,
        "rooms": room_rows,
    }


def _mean_matched_spawn_xy_distance(left_humans, right_humans):
    if len(left_humans) != len(right_humans) or not left_humans:
        return None
    left_points = [_human_spawn_xy(human) for human in left_humans]
    right_points = [_human_spawn_xy(human) for human in right_humans]
    if any(point is None for point in left_points + right_points):
        return None
    best = None
    for permutation in permutations(range(len(right_points))):
        mean_distance = sum(
            math.hypot(
                left_points[index][0] - right_points[right_index][0],
                left_points[index][1] - right_points[right_index][1],
            )
            for index, right_index in enumerate(permutation)
        ) / float(len(left_points))
        if best is None or mean_distance < best:
            best = mean_distance
    return best


def _group_is_spatially_separated(group, selected, min_distance_m):
    if float(min_distance_m or 0.0) <= 0.0:
        return True
    group_humans = group.get("humans", [])
    for scene in selected:
        if scene.get("room") != group.get("room"):
            continue
        scene_humans = scene.get("humans", [])
        mean_distance = _mean_matched_spawn_xy_distance(group_humans, scene_humans)
        if mean_distance is not None and mean_distance < float(min_distance_m):
            return False
    return True


def _group_candidate_score(
    candidate,
    selected,
    spawn_lookup,
    selection_seed=0,
    interhuman_selection_weight=0.0,
    interhuman_selection_target_m=0.0,
    rug_support_selection_weight=0.0,
    max_rug_support_reuse=0,
    selected_motion_usage_counts=None,
    selected_identity_usage_counts=None,
    max_selected_motion_usage_per_manifest=0,
    max_selected_identity_usage_per_manifest=0,
    min_selected_spawn_configuration_distance_m=0.0,
):
    group = candidate["group"]
    humans = group["humans"]
    human_count = int(group.get("human_count", len(humans)))
    used_spawns = Counter(
        human["spawn_pose_index"]
        for scene in selected
        for human in scene["humans"]
    )
    used_spawn_positions = [
        _human_spawn_xy(human)
        for scene in selected
        if scene.get("room") == group.get("room")
        for human in scene.get("humans", [])
    ]
    used_spawn_positions = [point for point in used_spawn_positions if point is not None]
    if selected_motion_usage_counts is not None:
        # The manifest selector is called room-by-room, so local `selected`
        # does not capture motions already consumed by previous rooms.
        # Prefer the live manifest-wide counters when available.
        used_motions = Counter(selected_motion_usage_counts)
    else:
        used_motions = Counter(
            _normalize_motion_id(human["motion_id"])
            for scene in selected
            for human in scene["humans"]
        )
    if selected_identity_usage_counts is not None:
        used_identities = Counter(selected_identity_usage_counts)
    else:
        used_identities = Counter(
            _motion_identity(human["motion_id"])
            for scene in selected
            for human in scene["humans"]
        )
    used_activities = Counter(
        human["activity_hint"]
        for scene in selected
        for human in scene["humans"]
        if human.get("activity_hint") is not None
    )
    room_human_count_counts = Counter(
        (scene["room"], len(scene["humans"]))
        for scene in selected
    )

    score = 0.0
    group_motion_ids = [_normalize_motion_id(human["motion_id"]) for human in humans]
    group_identity_ids = [_motion_identity(human["motion_id"]) for human in humans]
    group_spawn_indices = [
        int(human.get("spawn_pose_index", human.get("spawn_index")))
        for human in humans
    ]
    group_activity_hints = []
    for human in humans:
        spawn_pose_index = int(
            human.get("spawn_pose_index", human.get("spawn_index"))
        )
        motion_id = _normalize_motion_id(human["motion_id"])
        identity_id = _motion_identity(human["motion_id"])
        metadata_spawn_pose = spawn_lookup[spawn_pose_index]
        activity_hint = metadata_spawn_pose.get("activity_hint")
        group_activity_hints.append(activity_hint)
        candidate_xy = _human_spawn_xy({"spawn_pose": metadata_spawn_pose})
        if float(min_selected_spawn_configuration_distance_m or 0.0) > 0.0 and candidate_xy is not None:
            min_selected_distance = min(
                (
                    math.hypot(candidate_xy[0] - selected_xy[0], candidate_xy[1] - selected_xy[1])
                    for selected_xy in used_spawn_positions
                ),
                default=None,
            )
            if min_selected_distance is None or min_selected_distance >= float(min_selected_spawn_configuration_distance_m):
                score += 100.0
            else:
                proximity = 1.0 - min_selected_distance / float(min_selected_spawn_configuration_distance_m)
                score -= 20.0 + 120.0 * proximity
        else:
            score += 100.0 if used_spawns[spawn_pose_index] == 0 else -20.0 * used_spawns[spawn_pose_index]
        score += 110.0 if used_motions[motion_id] == 0 else -55.0 * (used_motions[motion_id] ** 2)
        score += 60.0 if used_identities[identity_id] == 0 else -22.0 * (used_identities[identity_id] ** 2)
        if activity_hint is not None:
            score += 10.0 if used_activities[activity_hint] == 0 else -2.0 * used_activities[activity_hint]

    if len(set(group_motion_ids)) == len(group_motion_ids):
        score += 140.0
    else:
        score -= 160.0
    if len(set(group_identity_ids)) == len(group_identity_ids):
        score += 80.0
    else:
        score -= 60.0
    if len(set(group_spawn_indices)) == len(group_spawn_indices):
        score += 50.0

    activity_values = [value for value in group_activity_hints if value is not None]
    if len(set(activity_values)) == len(activity_values) and activity_values:
        score += 20.0

    score += 35.0 * max(0, human_count - 1)
    score -= 40.0 * room_human_count_counts[(group["room"], human_count)]
    score += float(group.get("min_interhuman_distance_m") or 0.0)
    score += _interhuman_selection_bonus(
        group,
        interhuman_selection_weight=interhuman_selection_weight,
        interhuman_selection_target_m=interhuman_selection_target_m,
    )
    score += float(rug_support_selection_weight) * float(_rug_support_human_count(group))
    score += _candidate_tiebreak_value(group["group_id"], selection_seed)
    return score


def _group_candidate_score_with_spatial(
    metadata,
    candidate,
    selected,
    spawn_lookup,
    selection_seed=0,
    distance_bins_m=DEFAULT_CAMERA_DISTANCE_BINS_M,
    near_seam_threshold_deg=20.0,
    azimuth_bin_count=DEFAULT_AZIMUTH_BIN_COUNT,
    spatial_diversity_weight=50.0,
    motion_diversity_weight=1.0,
    distance_diversity_weight=4.0,
    azimuth_diversity_weight=2.0,
    seam_diversity_weight=2.0,
    scale_diversity_weight=2.0,
    multi_depth_weight=2.0,
    spatial_selection_mode="legacy",
    interhuman_selection_weight=0.0,
    interhuman_selection_target_m=0.0,
    rug_support_selection_weight=0.0,
    max_rug_support_reuse=0,
    selected_motion_usage_counts=None,
    selected_identity_usage_counts=None,
    max_selected_motion_usage_per_manifest=0,
    max_selected_identity_usage_per_manifest=0,
    min_selected_spawn_configuration_distance_m=0.0,
):
    base_score = _group_candidate_score(
        candidate,
        selected,
        spawn_lookup,
        selection_seed,
        interhuman_selection_weight=interhuman_selection_weight,
        interhuman_selection_target_m=interhuman_selection_target_m,
        rug_support_selection_weight=rug_support_selection_weight,
        selected_motion_usage_counts=selected_motion_usage_counts,
        selected_identity_usage_counts=selected_identity_usage_counts,
        max_selected_motion_usage_per_manifest=max_selected_motion_usage_per_manifest,
        max_selected_identity_usage_per_manifest=max_selected_identity_usage_per_manifest,
        min_selected_spawn_configuration_distance_m=min_selected_spawn_configuration_distance_m,
    )
    group = candidate["group"]
    summary = _scene_spatial_camera_summary(
        metadata,
        group["room"],
        [
            {
                "motion_id": human["motion_id"],
                "position_xyz_m": (human.get("spawn_pose") or {}).get("position_xyz"),
            }
            for human in group.get("humans", [])
        ],
        distance_bins_m=distance_bins_m,
        near_seam_threshold_deg=near_seam_threshold_deg,
        azimuth_bin_count=azimuth_bin_count,
    )
    if str(spatial_selection_mode) != "erp":
        spatial_bonus = (
            4.0 * len(set(summary.get("distance_bin_coverage", [])) - {
                bin_name
                for scene in selected
                for bin_name in (scene.get("spatial_camera") or {}).get("distance_bin_coverage", [])
            })
            + 2.0 * len(set(summary.get("azimuth_bin_coverage", [])) - {
                bin_name
                for scene in selected
                for bin_name in (scene.get("spatial_camera") or {}).get("azimuth_bin_coverage", [])
            })
            + 2.0 * float(summary.get("has_near_seam_human", False))
            + 2.0 * float(summary.get("has_close_human", False))
            + 1.5 * float(summary.get("has_far_human", False))
            + 2.0 * float(summary.get("has_multi_depth_humans", False))
            + 1.5 * float(summary.get("multi_human_occlusion_risk_score", 0.0))
        )
        return (float(base_score) * float(motion_diversity_weight)) + (
            float(spatial_bonus + summary.get("erp_difficulty_score", 0.0)) * float(spatial_diversity_weight)
        )
    used_distance_bins = {
        bin_name
        for scene in selected
        for bin_name in (scene.get("spatial_camera") or {}).get("distance_bin_coverage", [])
    }
    used_azimuth_bins = {
        bin_name
        for scene in selected
        for bin_name in (scene.get("spatial_camera") or {}).get("azimuth_bin_coverage", [])
    }
    used_scale_bins = {
        bin_name
        for scene in selected
        for bin_name in (scene.get("spatial_camera") or {}).get("scale_bin_coverage", [])
    }
    novel_distance_bins = len(set(summary.get("distance_bin_coverage", [])) - used_distance_bins)
    novel_azimuth_bins = len(set(summary.get("azimuth_bin_coverage", [])) - used_azimuth_bins)
    novel_scale_bins = len(set(summary.get("scale_bin_coverage", [])) - used_scale_bins)
    spatial_bonus = (
        float(distance_diversity_weight) * novel_distance_bins
        + float(azimuth_diversity_weight) * novel_azimuth_bins
        + float(seam_diversity_weight) * float(summary.get("near_seam_human_count", 0))
        + float(seam_diversity_weight) * float(summary.get("seam_crossing_risk_human_count", 0))
        + float(scale_diversity_weight) * novel_scale_bins
        + float(multi_depth_weight) * float(summary.get("has_multi_depth_humans", False))
        + 1.5 * float(summary.get("multi_human_occlusion_risk_score", 0.0))
        + 0.5 * float(summary.get("has_close_human", False))
        + 0.5 * float(summary.get("has_far_human", False))
    )
    return (float(base_score) * float(motion_diversity_weight)) + (
        float(spatial_bonus + summary.get("erp_difficulty_score", 0.0)) * float(spatial_diversity_weight)
    )


def _build_single_miniscene(room_name, ordinal, row, spawn_lookup, frame_start, frame_end):
    metadata_spawn_pose = spawn_lookup[row["spawn_index"]]
    human = _human_entry_from_spawn_pose(
        row["spawn_index"], row["motion_id"], metadata_spawn_pose
    )
    return {
        "miniscene_id": f"{room_name}__single__{ordinal:03d}",
        "room": room_name,
        "scene_type": "single_human",
        "humans": [human],
        "validation_summary": {
            "scene_collision_pass": True,
            "interhuman_mode": None,
            "single_pair_reasons": list(row.get("reasons", [])),
        },
        "diversity_tags": [
            "single_human",
            human["activity_hint"],
            human["source"],
        ],
        "render_options": {
            "frame_start": int(frame_start),
            "frame_end": int(frame_end),
            "use_natural_timing": True,
        },
    }


def _build_group_miniscene(
    room_name, ordinal, group, spawn_lookup, frame_start, frame_end
):
    humans = []
    activity_hints = []
    sources = []
    for group_human in group["humans"]:
        metadata_spawn_pose = spawn_lookup[group_human["spawn_index"]]
        human = _human_entry_from_spawn_pose(
            group_human["spawn_index"], group_human["motion_id"], metadata_spawn_pose
        )
        humans.append(human)
        activity_hints.append(human["activity_hint"])
        sources.append(human["source"])
    human_count = len(humans)
    duplicate_motion_ids_present = len({human["motion_id"] for human in humans}) != len(humans)
    duplicate_identity_ids_present = len({_motion_identity(human["motion_id"]) for human in humans}) != len(humans)
    return {
        "miniscene_id": f"{room_name}__{human_count}_human__{ordinal:03d}",
        "room": room_name,
        "scene_type": "multi_human" if human_count > 2 else "two_human",
        "human_count": human_count,
        "duplicate_motion_ids_present": bool(duplicate_motion_ids_present),
        "duplicate_identity_ids_present": bool(duplicate_identity_ids_present),
        "humans": humans,
        "validation_summary": {
            "scene_collision_pass": True,
            "interhuman_mode": group.get("interhuman_mode"),
            "interhuman_shape": group.get("interhuman_shape"),
            "interhuman_capsule_radius_m": group.get("interhuman_capsule_radius_m"),
            "interhuman_window_frames": group.get("interhuman_window_frames"),
            "min_interhuman_distance_m": group.get("min_interhuman_distance_m"),
            "min_interhuman_root_xy_distance_m": group.get(
                "min_interhuman_root_xy_distance_m"
            ),
            "min_interhuman_capsule_distance_m": group.get(
                "min_interhuman_capsule_distance_m"
            ),
            "capsule_clearance_m": group.get("capsule_clearance_m"),
            "min_interhuman_skeleton_distance_m": group.get(
                "min_interhuman_skeleton_distance_m"
            ),
            "skeleton_clearance_m": group.get("skeleton_clearance_m"),
            "skeleton_required_threshold_m": group.get("skeleton_required_threshold_m"),
            "skeleton_left_segment": group.get("skeleton_left_segment"),
            "skeleton_right_segment": group.get("skeleton_right_segment"),
            "min_interhuman_distance_frame_index": group.get(
                "min_interhuman_distance_frame_index"
            ),
            "min_interhuman_distance_left_frame_index": group.get(
                "min_interhuman_distance_left_frame_index"
            ),
            "min_interhuman_distance_right_frame_index": group.get(
                "min_interhuman_distance_right_frame_index"
            ),
            "min_interhuman_distance_frame_offset": group.get(
                "min_interhuman_distance_frame_offset"
            ),
            "interhuman_overlap_area_m2": group.get("interhuman_overlap_area_m2"),
        },
        "diversity_tags": [
            f"{human_count}_human",
            *sorted(set(activity_hints)),
            *sorted(set(sources)),
        ],
        "render_options": {
            "frame_start": int(frame_start),
            "frame_end": int(frame_end),
            "use_natural_timing": True,
        },
    }


def _select_diverse_single_miniscenes(
    room_name, rows, spawn_lookup, max_count, frame_start, frame_end,
    selected_motion_usage_counts=None, selected_identity_usage_counts=None,
    max_selected_motion_usage_per_manifest=0, max_selected_identity_usage_per_manifest=0,
    min_selected_spawn_configuration_distance_m=0.0,
):
    motions = selected_motion_usage_counts if selected_motion_usage_counts is not None else Counter()
    identities = selected_identity_usage_counts if selected_identity_usage_counts is not None else Counter()
    selected = []
    remaining = [{"row": row} for row in rows]
    distance = float(min_selected_spawn_configuration_distance_m)
    while remaining and len(selected) < int(max_count):
        eligible = []
        for candidate in remaining:
            row = candidate["row"]
            mid = _normalize_motion_id(row["motion_id"])
            identity = _motion_identity(mid)
            if max_selected_motion_usage_per_manifest and motions[mid] >= max_selected_motion_usage_per_manifest:
                continue
            if max_selected_identity_usage_per_manifest and identities[identity] >= max_selected_identity_usage_per_manifest:
                continue
            xy = spawn_lookup[row["spawn_index"]]["position_xyz"][:2]
            if distance > 0 and any(math.dist(xy, scene["humans"][0]["position_xyz_m"][:2]) < distance - 1e-9 for scene in selected):
                continue
            eligible.append(candidate)
        if not eligible:
            break
        best = max(eligible, key=lambda candidate: (
            _single_candidate_score(candidate, selected, spawn_lookup),
            -candidate["row"]["spawn_index"], candidate["row"]["motion_id"],
        ))
        scene = _build_single_miniscene(room_name, len(selected), best["row"], spawn_lookup, frame_start, frame_end)
        selected.append(scene)
        mid = _normalize_motion_id(best["row"]["motion_id"])
        motions[mid] += 1
        identities[_motion_identity(mid)] += 1
        remaining.remove(best)
    return selected


def _validate_selection_constraints(manifest):
    """Admission for newly constructed manifests; historical files stay untouched."""
    motions = Counter(_normalize_motion_id(h["motion_id"]) for s in manifest["miniscenes"] for h in s["humans"])
    identities = Counter(_motion_identity(h["motion_id"]) for s in manifest["miniscenes"] for h in s["humans"])
    for label, counts, key in [("motion", motions, "max_selected_motion_usage_per_manifest"), ("identity", identities, "max_selected_identity_usage_per_manifest")]:
        cap = int(manifest.get(key, 0))
        if cap < 0 or cap and any(n > cap for n in counts.values()):
            raise ValueError("Declared hard " + label + " cap violated")
    distance = float(manifest.get("min_selected_spawn_configuration_distance_m", 0.))
    if not math.isfinite(distance) or distance < 0:
        raise ValueError("Invalid physical spawn distance")
    singles = defaultdict(list)
    for scene in manifest["miniscenes"]:
        if len(scene["humans"]) == 1:
            xy = scene["humans"][0]["position_xyz_m"][:2]
            if distance > 0 and any(math.dist(xy, other) < distance - 1e-9 for other in singles[scene["room"]]):
                raise ValueError("Declared mono XY separation violated")
            singles[scene["room"]].append(xy)
    if dict(sorted(motions.items())) != manifest["selected_motion_usage_counts"] or dict(sorted(identities.items())) != manifest["selected_identity_usage_counts"]:
        raise ValueError("Usage metadata differs from selected assignments")
    return manifest


def _select_diverse_group_miniscenes(
    metadata,
    room_name,
    groups,
    spawn_lookup,
    max_count,
    frame_start,
    frame_end,
    selection_seed=0,
    allow_duplicate_motion_in_group=False,
    enable_spatial_camera_selection=False,
    distance_bins_m=DEFAULT_CAMERA_DISTANCE_BINS_M,
    near_seam_threshold_deg=20.0,
    azimuth_bin_count=DEFAULT_AZIMUTH_BIN_COUNT,
    spatial_diversity_weight=50.0,
    motion_diversity_weight=1.0,
    distance_diversity_weight=4.0,
    azimuth_diversity_weight=2.0,
    seam_diversity_weight=2.0,
    scale_diversity_weight=2.0,
    multi_depth_weight=2.0,
    spatial_selection_mode="legacy",
    return_candidate_pool=False,
    interhuman_selection_weight=0.0,
    interhuman_selection_target_m=0.0,
    rug_support_selection_weight=0.0,
    max_rug_support_reuse=0,
    selected_motion_usage_counts=None,
    selected_identity_usage_counts=None,
    max_selected_motion_usage_per_manifest=0,
    max_selected_identity_usage_per_manifest=0,
    min_selected_spawn_configuration_distance_m=0.0,
):
    candidates = []
    for group in groups:
        motion_ids = [human["motion_id"] for human in group.get("humans", [])]
        has_duplicate_motion_ids = len(set(motion_ids)) != len(motion_ids)
        if has_duplicate_motion_ids and not allow_duplicate_motion_in_group:
            continue
        candidates.append({"group": group})
    candidate_pool = [
        _build_group_scene_candidate(
            metadata,
            room_name,
            candidate["group"],
            spawn_lookup,
            ordinal=index,
            frame_start=frame_start,
            frame_end=frame_end,
            distance_bins_m=distance_bins_m,
            near_seam_threshold_deg=near_seam_threshold_deg,
            azimuth_bin_count=azimuth_bin_count,
        )
        for index, candidate in enumerate(candidates)
    ] if return_candidate_pool else None
    selected = []
    remaining = list(candidates)
    selected_motion_usage_counts = selected_motion_usage_counts if selected_motion_usage_counts is not None else Counter()
    selected_identity_usage_counts = selected_identity_usage_counts if selected_identity_usage_counts is not None else Counter()
    while remaining and len(selected) < int(max_count):
        eligible = [
            candidate
            for candidate in remaining
            if _group_is_spatially_separated(
                candidate["group"],
                selected,
                min_selected_spawn_configuration_distance_m,
            )
        ]
        if not eligible:
            print(
                "BEDLAM360 planner progress: spatial selection exhausted "
                f"room={room_name} "
                f"selected_in_room={len(selected)} "
                f"remaining_candidates={len(remaining)} "
                f"min_configuration_distance_m={float(min_selected_spawn_configuration_distance_m):.3f}",
                flush=True,
            )
            break
        if int(max_rug_support_reuse or 0) > 0:
            selected_rug_counts = Counter(
                signature
                for scene in selected
                for signature in _rug_support_signatures_from_humans(scene.get("humans", []))
            )
            capped = []
            for candidate in eligible:
                signatures = _rug_support_signatures_from_group(candidate["group"])
                if any(
                    selected_rug_counts[signature] >= int(max_rug_support_reuse)
                    for signature in signatures
                ):
                    continue
                capped.append(candidate)
            eligible = capped
            if not eligible:
                print(
                    "BEDLAM360 planner progress: rug support reuse cap exhausted "
                    f"room={room_name} "
                    f"selected_in_room={len(selected)} "
                    f"max_rug_support_reuse={int(max_rug_support_reuse)}",
                    flush=True,
                )
                break
        if int(max_selected_motion_usage_per_manifest or 0) > 0 or int(max_selected_identity_usage_per_manifest or 0) > 0:
            capped = []
            for candidate in eligible:
                group_motion_counts = Counter(
                    _normalize_motion_id(human.get("motion_id"))
                    for human in candidate["group"].get("humans", [])
                )
                group_identity_counts = Counter(
                    _motion_identity(human.get("motion_id"))
                    for human in candidate["group"].get("humans", [])
                )
                if int(max_selected_motion_usage_per_manifest or 0) > 0 and any(
                    selected_motion_usage_counts[motion_id] + count > int(max_selected_motion_usage_per_manifest)
                    for motion_id, count in group_motion_counts.items()
                ):
                    continue
                if int(max_selected_identity_usage_per_manifest or 0) > 0 and any(
                    selected_identity_usage_counts[identity_id] + count > int(max_selected_identity_usage_per_manifest)
                    for identity_id, count in group_identity_counts.items()
                ):
                    continue
                capped.append(candidate)
            eligible = capped
            if not eligible:
                print(
                    "BEDLAM360 planner progress: manifest usage caps exhausted "
                    f"room={room_name} "
                    f"selected_in_room={len(selected)} "
                    f"max_motion_usage={int(max_selected_motion_usage_per_manifest or 0)} "
                    f"max_identity_usage={int(max_selected_identity_usage_per_manifest or 0)}",
                    flush=True,
                )
                break
        if enable_spatial_camera_selection:
            best = max(
                eligible,
                key=lambda candidate: (
                    _group_candidate_score_with_spatial(
                        metadata,
                        candidate,
                        selected,
                        spawn_lookup,
                        selection_seed=selection_seed,
                        distance_bins_m=distance_bins_m,
                        near_seam_threshold_deg=near_seam_threshold_deg,
                        azimuth_bin_count=azimuth_bin_count,
                        spatial_diversity_weight=spatial_diversity_weight,
                        motion_diversity_weight=motion_diversity_weight,
                        distance_diversity_weight=distance_diversity_weight,
                        azimuth_diversity_weight=azimuth_diversity_weight,
                        seam_diversity_weight=seam_diversity_weight,
                        scale_diversity_weight=scale_diversity_weight,
                        multi_depth_weight=multi_depth_weight,
                        spatial_selection_mode=spatial_selection_mode,
                        interhuman_selection_weight=interhuman_selection_weight,
                        interhuman_selection_target_m=interhuman_selection_target_m,
                        rug_support_selection_weight=rug_support_selection_weight,
                        selected_motion_usage_counts=selected_motion_usage_counts,
                        selected_identity_usage_counts=selected_identity_usage_counts,
                        max_selected_motion_usage_per_manifest=max_selected_motion_usage_per_manifest,
                        max_selected_identity_usage_per_manifest=max_selected_identity_usage_per_manifest,
                        min_selected_spawn_configuration_distance_m=min_selected_spawn_configuration_distance_m,
                    ),
                    int(candidate["group"].get("human_count", len(candidate["group"].get("humans", [])))),
                    float(candidate["group"].get("min_interhuman_distance_m") or 0.0),
                    _candidate_tiebreak_value(candidate["group"]["group_id"], selection_seed),
                    candidate["group"]["group_id"],
                ),
            )
        else:
            best = max(
                eligible,
                key=lambda candidate: (
                    _group_candidate_score(
                        candidate,
                        selected,
                        spawn_lookup,
                        selection_seed,
                        interhuman_selection_weight=interhuman_selection_weight,
                        interhuman_selection_target_m=interhuman_selection_target_m,
                        rug_support_selection_weight=rug_support_selection_weight,
                        selected_motion_usage_counts=selected_motion_usage_counts,
                        selected_identity_usage_counts=selected_identity_usage_counts,
                        max_selected_motion_usage_per_manifest=max_selected_motion_usage_per_manifest,
                        max_selected_identity_usage_per_manifest=max_selected_identity_usage_per_manifest,
                        min_selected_spawn_configuration_distance_m=min_selected_spawn_configuration_distance_m,
                    ),
                    int(candidate["group"].get("human_count", len(candidate["group"].get("humans", [])))),
                    float(candidate["group"].get("min_interhuman_distance_m") or 0.0),
                    _candidate_tiebreak_value(candidate["group"]["group_id"], selection_seed),
                    candidate["group"]["group_id"],
                ),
            )
        ordinal = len(selected)
        scene = _build_group_miniscene(
            room_name,
            ordinal,
            best["group"],
            spawn_lookup,
            frame_start,
            frame_end,
        )
        scene["spatial_camera"] = _scene_spatial_camera_summary(
            metadata,
            room_name,
            scene.get("humans", []),
            distance_bins_m=distance_bins_m,
            near_seam_threshold_deg=near_seam_threshold_deg,
            azimuth_bin_count=azimuth_bin_count,
        )
        selected.append(scene)
        for human in scene.get("humans", []):
            selected_motion_usage_counts[_normalize_motion_id(human.get("motion_id"))] += 1
            selected_identity_usage_counts[_motion_identity(human.get("motion_id"))] += 1
        remaining.remove(best)
    if return_candidate_pool:
        return selected, candidate_pool
    return selected


def _build_miniscene_manifest(
    metadata,
    scene_path,
    valid_single_by_room,
    valid_two_by_room,
    max_single_per_room,
    max_two_human_per_room,
    frame_start,
    frame_end,
    min_human_count=2,
    max_human_count=4,
    selection_seed=0,
    allow_duplicate_motion_in_group=False,
    motion_set_report=None,
    enable_spatial_camera_selection=False,
    distance_bins_m=DEFAULT_CAMERA_DISTANCE_BINS_M,
    near_seam_threshold_deg=20.0,
    azimuth_bin_count=DEFAULT_AZIMUTH_BIN_COUNT,
    spatial_diversity_weight=50.0,
    motion_diversity_weight=1.0,
    distance_diversity_weight=4.0,
    azimuth_diversity_weight=2.0,
    seam_diversity_weight=2.0,
    scale_diversity_weight=2.0,
    multi_depth_weight=2.0,
    spatial_selection_mode="legacy",
    enable_spatial_dedup=False,
    spatial_dedup_xy_threshold_m=0.4,
    spatial_dedup_report_only=False,
    interhuman_selection_weight=0.0,
    interhuman_selection_target_m=0.0,
    rug_support_selection_weight=0.0,
    max_rug_support_reuse=0,
    max_selected_motion_usage_per_manifest=0,
    max_selected_identity_usage_per_manifest=0,
    min_selected_spawn_configuration_distance_m=0.3,
    max_scenes_per_room=0,
    human_scene_mode="legacy",
    motion_loop_mode="pingpong",
):
    if min(max_selected_motion_usage_per_manifest, max_selected_identity_usage_per_manifest) < 0:
        raise ValueError("Usage caps must be nonnegative")
    if not math.isfinite(float(min_selected_spawn_configuration_distance_m)) or min_selected_spawn_configuration_distance_m < 0:
        raise ValueError("Physical spawn distance must be finite and nonnegative")
    spawn_lookup = _spawn_pose_lookup(metadata)
    room_names = sorted(room.get("name") for room in metadata.get("rooms", []))
    miniscenes = []
    selected_per_room = {}
    single_count = 0
    multi_count = 0
    selected_human_count_distribution = Counter()
    selected_motion_usage_counts_live = Counter()
    selected_identity_usage_counts_live = Counter()
    multi_candidate_pool = []
    min_human_count = int(min_human_count)
    max_human_count = max(int(max_human_count), min_human_count)
    for room_name in room_names:
        room_scene_budget = int(max_scenes_per_room or 0)
        single_selection_limit = int(max_single_per_room)
        multi_selection_limit = int(max_two_human_per_room)
        if room_scene_budget > 0:
            # The two explicit quotas make mixed mode deterministic while the
            # total budget remains a hard per-room ceiling.  A caller that
            # needs a different balance can set the two quotas explicitly.
            single_selection_limit = min(single_selection_limit, room_scene_budget)
            multi_selection_limit = min(
                multi_selection_limit,
                max(0, room_scene_budget - single_selection_limit),
            )
        room_singles = []
        if min_human_count <= 1 and single_selection_limit > 0:
            room_singles = _select_diverse_single_miniscenes(
                room_name,
                valid_single_by_room.get(room_name, []),
                spawn_lookup,
                single_selection_limit,
                frame_start,
                frame_end,
                selected_motion_usage_counts=selected_motion_usage_counts_live,
                selected_identity_usage_counts=selected_identity_usage_counts_live,
                max_selected_motion_usage_per_manifest=max_selected_motion_usage_per_manifest,
                max_selected_identity_usage_per_manifest=max_selected_identity_usage_per_manifest,
                min_selected_spawn_configuration_distance_m=min_selected_spawn_configuration_distance_m,
            )
        room_groups = [
            group
            for group in valid_two_by_room.get(room_name, [])
            if min_human_count <= int(group.get("human_count", len(group.get("humans", [])))) <= max_human_count
        ]
        room_multis_result = _select_diverse_group_miniscenes(
            metadata,
            room_name,
            room_groups,
            spawn_lookup,
            multi_selection_limit,
            frame_start,
            frame_end,
            selection_seed=selection_seed,
            allow_duplicate_motion_in_group=allow_duplicate_motion_in_group,
            enable_spatial_camera_selection=enable_spatial_camera_selection,
            distance_bins_m=distance_bins_m,
            near_seam_threshold_deg=near_seam_threshold_deg,
            azimuth_bin_count=azimuth_bin_count,
            spatial_diversity_weight=spatial_diversity_weight,
            motion_diversity_weight=motion_diversity_weight,
            distance_diversity_weight=distance_diversity_weight,
            azimuth_diversity_weight=azimuth_diversity_weight,
            seam_diversity_weight=seam_diversity_weight,
            scale_diversity_weight=scale_diversity_weight,
            multi_depth_weight=multi_depth_weight,
            spatial_selection_mode=spatial_selection_mode,
            return_candidate_pool=bool(enable_spatial_dedup),
            interhuman_selection_weight=interhuman_selection_weight,
            interhuman_selection_target_m=interhuman_selection_target_m,
            rug_support_selection_weight=rug_support_selection_weight,
            max_rug_support_reuse=max_rug_support_reuse,
            selected_motion_usage_counts=selected_motion_usage_counts_live,
            selected_identity_usage_counts=selected_identity_usage_counts_live,
            max_selected_motion_usage_per_manifest=max_selected_motion_usage_per_manifest,
            max_selected_identity_usage_per_manifest=max_selected_identity_usage_per_manifest,
            min_selected_spawn_configuration_distance_m=min_selected_spawn_configuration_distance_m,
        )
        if enable_spatial_dedup:
            room_multis, room_candidate_pool = room_multis_result
            multi_candidate_pool.extend(room_candidate_pool)
        else:
            room_multis = room_multis_result
        selected_per_room[room_name] = {
            "single_human": len(room_singles),
            "multi_human": len(room_multis),
            "human_count_distribution": dict(
                sorted(
                    Counter(int(scene.get("human_count", len(scene.get("humans", [])))) for scene in room_multis).items()
                )
            ),
            "total": len(room_singles) + len(room_multis),
        }
        miniscenes.extend(room_singles)
        miniscenes.extend(room_multis)
        single_count += len(room_singles)
        multi_count += len(room_multis)
        for scene in room_multis:
            selected_human_count_distribution[int(scene.get("human_count", len(scene.get("humans", []))))] += 1
    spatial_dedup_report = None
    if enable_spatial_dedup:
        deduped_multi_scenes, spatial_dedup_report = _post_select_spatial_dedup(
            [scene for scene in miniscenes if int(scene.get("human_count", len(scene.get("humans", [])))) >= 2],
            multi_candidate_pool,
            enable_spatial_dedup=enable_spatial_dedup,
            spatial_dedup_xy_threshold_m=spatial_dedup_xy_threshold_m,
            spatial_dedup_report_only=spatial_dedup_report_only,
            max_rug_support_reuse=max_rug_support_reuse,
            max_multi_human_per_room=max_two_human_per_room,
            max_selected_motion_usage_per_manifest=max_selected_motion_usage_per_manifest,
            max_selected_identity_usage_per_manifest=max_selected_identity_usage_per_manifest,
        )
        kept_multi_ids = {scene.get("miniscene_id") for scene in deduped_multi_scenes}
        miniscenes = [
            scene
            for scene in miniscenes
            if int(scene.get("human_count", len(scene.get("humans", [])))) < 2
            or scene.get("miniscene_id") in kept_multi_ids
        ]
        new_multi_ids = {
            scene.get("miniscene_id")
            for scene in deduped_multi_scenes
            if scene.get("miniscene_id") not in {existing.get("miniscene_id") for existing in miniscenes}
        }
        miniscenes.extend(
            scene for scene in deduped_multi_scenes
            if scene.get("miniscene_id") in new_multi_ids
        )
        selected_per_room = {}
        single_count = 0
        multi_count = 0
        selected_human_count_distribution = Counter()
        room_scene_rows = defaultdict(list)
        for scene in miniscenes:
            room_scene_rows[scene.get("room")].append(scene)
        for room_name in room_names:
            room_scenes = room_scene_rows.get(room_name, [])
            room_singles = [
                scene for scene in room_scenes
                if int(scene.get("human_count", len(scene.get("humans", [])))) <= 1
            ]
            room_multis = [
                scene for scene in room_scenes
                if int(scene.get("human_count", len(scene.get("humans", [])))) >= 2
            ]
            selected_per_room[room_name] = {
                "single_human": len(room_singles),
                "multi_human": len(room_multis),
                "human_count_distribution": dict(
                    sorted(
                        Counter(int(scene.get("human_count", len(scene.get("humans", [])))) for scene in room_multis).items()
                    )
                ),
                "total": len(room_singles) + len(room_multis),
            }
            single_count += len(room_singles)
            multi_count += len(room_multis)
            for scene in room_multis:
                selected_human_count_distribution[int(scene.get("human_count", len(scene.get("humans", []))))] += 1
    duplicate_multi_motion_count = sum(
        1
        for scene in miniscenes
        if int(scene.get("human_count", len(scene.get("humans", [])))) >= 2
        and bool(scene.get("duplicate_motion_ids_present"))
    )
    duplicate_multi_identity_count = sum(
        1
        for scene in miniscenes
        if int(scene.get("human_count", len(scene.get("humans", [])))) >= 2
        and bool(scene.get("duplicate_identity_ids_present"))
    )
    selected_motion_usage_counts = Counter()
    selected_identity_usage_counts = Counter()
    for scene in miniscenes:
        for human in scene.get("humans", []):
            selected_motion_usage_counts[_normalize_motion_id(human.get("motion_id"))] += 1
            selected_identity_usage_counts[_motion_identity(human.get("motion_id"))] += 1
    rooms_without_renderable_miniscenes = sorted(
        room_name
        for room_name, row in selected_per_room.items()
        if int(row["total"]) == 0
    )
    return _validate_selection_constraints({
        "selection_contract_version": 2,
        "motion_loop_mode": str(motion_loop_mode),
        "proxy_contract": proxy_geometry.CONTRACT,
        "spatial_distance_reference": "spawn_XY_metres_per_room__yaw_ignored",
        "scene_path": str(scene_path),
        "motion_set": motion_set_report,
        "enable_spatial_camera_selection": bool(enable_spatial_camera_selection),
        "spatial_selection_mode": str(spatial_selection_mode),
        "enable_spatial_dedup": bool(enable_spatial_dedup),
        "spatial_dedup_xy_threshold_m": float(spatial_dedup_xy_threshold_m),
        "spatial_dedup_report_only": bool(spatial_dedup_report_only),
        "interhuman_selection_weight": float(interhuman_selection_weight),
        "interhuman_selection_target_m": float(interhuman_selection_target_m),
        "rug_support_selection_weight": float(rug_support_selection_weight),
        "max_rug_support_reuse": int(max_rug_support_reuse),
        "max_single_per_room": int(max_single_per_room),
        "max_two_human_per_room": int(max_two_human_per_room),
        "max_selected_motion_usage_per_manifest": int(max_selected_motion_usage_per_manifest or 0),
        "max_selected_identity_usage_per_manifest": int(max_selected_identity_usage_per_manifest or 0),
        "min_selected_spawn_configuration_distance_m": float(min_selected_spawn_configuration_distance_m or 0.0),
        "max_scenes_per_room": int(max_scenes_per_room or 0),
        "human_scene_mode": str(human_scene_mode),
        "min_human_count": min_human_count,
        "max_human_count": max_human_count,
        "selection_seed": int(selection_seed),
        "allow_duplicate_motion_in_group": bool(allow_duplicate_motion_in_group),
        "frame_start": int(frame_start),
        "frame_end": int(frame_end),
        "use_natural_timing": True,
        "selected_per_room": selected_per_room,
        "rooms_without_renderable_miniscenes": rooms_without_renderable_miniscenes,
        "selected_single_human_count": single_count,
        "selected_multi_human_count": multi_count,
        "selected_two_human_count": selected_human_count_distribution.get(2, 0),
        "selected_three_human_count": selected_human_count_distribution.get(3, 0),
        "selected_four_human_count": selected_human_count_distribution.get(4, 0),
        "selected_human_count_distribution": dict(sorted(selected_human_count_distribution.items())),
        "selected_multi_human_duplicate_motion_count": duplicate_multi_motion_count,
        "selected_multi_human_duplicate_identity_count": duplicate_multi_identity_count,
        "selected_motion_usage_counts": dict(sorted(selected_motion_usage_counts.items())),
        "selected_identity_usage_counts": dict(sorted(selected_identity_usage_counts.items())),
        "total_selected_miniscenes": len(miniscenes),
        "spatial_dedup_report": spatial_dedup_report,
        "miniscenes": miniscenes,
    })


def _print_manifest_summary(manifest):
    print("")
    print("Mini-scene manifest summary")
    print(f"Total selected mini-scenes: {manifest['total_selected_miniscenes']}")
    print(f"Selected single-human count: {manifest['selected_single_human_count']}")
    print(f"Selected multi-human count: {manifest.get('selected_multi_human_count', 0)}")
    print(f"Selected two-human count: {manifest.get('selected_two_human_count', 0)}")
    print(f"Selected three-human count: {manifest.get('selected_three_human_count', 0)}")
    print(f"Selected four-human count: {manifest.get('selected_four_human_count', 0)}")
    human_count_distribution = manifest.get("selected_human_count_distribution") or {}
    if human_count_distribution:
        print(f"Selected human-count distribution: {human_count_distribution}")
    print(
        "Selected multi-human scenes with duplicate motion IDs: "
        f"{manifest.get('selected_multi_human_duplicate_motion_count', 0)}"
    )
    print(
        "Selected multi-human scenes with duplicate identity IDs: "
        f"{manifest.get('selected_multi_human_duplicate_identity_count', 0)}"
    )
    motion_set = manifest.get("motion_set") or {}
    print(
        f"Motion set mode: {motion_set.get('motion_set_mode')} "
        f"motion_id_count={motion_set.get('motion_id_count')}"
    )
    print("room | selected_single_human | selected_multi_human | total")
    for room_name in sorted(manifest.get("selected_per_room", {})):
        row = manifest["selected_per_room"][room_name]
        print(
            f"{room_name} | {row['single_human']} | {row['multi_human']} | {row['total']}"
        )
    rooms_without = manifest.get("rooms_without_renderable_miniscenes", [])
    if rooms_without:
        print("Rooms without renderable mini-scenes:")
        for room_name in rooms_without:
            print(f"  {room_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
    )
    parser.add_argument("--motion-root", type=Path, action="append", default=None)
    parser.add_argument("--motion-root-dir", type=Path, default=None)
    parser.add_argument("--npz-root", type=Path, default=DEFAULT_BEDLAM_NPZ_ROOT)
    parser.add_argument(
        "--npz-trans-ground-axes",
        choices=("xy", "xz"),
        default=DEFAULT_NPZ_TRANS_GROUND_AXES,
    )
    parser.add_argument("--valid-single-json", type=Path, default=None)
    parser.add_argument("--valid-two-human-json", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--interhuman-mode",
        choices=("swept", "synchronized"),
        default="synchronized",
    )
    parser.add_argument("--interhuman-margin-m", type=float, default=0.05)
    parser.add_argument(
        "--interhuman-shape",
        choices=("root_xy", "capsule_3d", "smplx_skeleton"),
        default="root_xy",
    )
    parser.add_argument(
        "--interhuman-capsule-radius-m",
        type=float,
        default=CAPSULE_RADIUS_M,
    )
    parser.add_argument("--interhuman-window-frames", type=int, default=3)
    parser.add_argument("--max-interhuman-pair-attempts-per-room", type=int, default=0)
    parser.add_argument("--target-interhuman-two-human-groups-per-room", type=int, default=0)
    parser.add_argument("--max-multihuman-clique-combos-per-room-size", type=int, default=0)
    parser.add_argument("--interhuman-selection-weight", type=float, default=0.0)
    parser.add_argument("--interhuman-selection-target-m", type=float, default=0.0)
    parser.add_argument(
        "--min-selected-interhuman-spawn-distance-m",
        type=float,
        default=1.5,
        help="Minimum initial root distance between any two humans selected in one mini-scene.",
    )
    parser.add_argument("--rug-support-selection-weight", type=float, default=0.0)
    parser.add_argument("--smplx-model-dir", type=Path, default=DEFAULT_SMPLX_MODEL_DIR)
    parser.add_argument("--smplx-skeleton-cache-dir", type=Path, default=None)
    parser.add_argument("--smplx-skeleton-batch-size", type=int, default=256)
    parser.add_argument("--near-miss-limit", type=int, default=50)
    parser.add_argument("--max-single-per-room", type=int, default=0)
    parser.add_argument("--max-two-human-per-room", type=int, default=20)
    parser.add_argument("--max-selected-motion-usage-per-manifest", type=int, default=0)
    parser.add_argument("--max-selected-identity-usage-per-manifest", type=int, default=0)
    parser.add_argument("--max-motion-roots-tested", type=int, default=None)
    parser.add_argument("--motion-root-selection-seed", type=int, default=0)
    parser.add_argument("--placement-search-seed", type=int, default=0)
    parser.add_argument(
        "--spawn-yaw-prior-mode",
        choices=("none", "room_center"),
        default="none",
        help="Prioritize spawn yaws that point toward the room center, especially near walls.",
    )
    parser.add_argument("--spawn-yaw-prior-near-wall-m", type=float, default=1.0)
    parser.add_argument("--spawn-yaw-prior-top-k-per-room", type=int, default=12)
    parser.add_argument(
        "--bedlam-forward-yaw-offset-deg",
        type=float,
        default=0.0,
        help="Offset applied to room-center yaw priors to match the visual BEDLAM forward direction.",
    )
    parser.add_argument("--add-center-facing-yaws", action="store_true", default=False)
    parser.add_argument(
        "--prefer-identity-diversity",
        action="store_true",
        default=False,
    )
    parser.add_argument("--min-human-count", type=int, default=2)
    parser.add_argument("--max-human-count", type=int, default=4)
    parser.add_argument(
        "--human-scene-mode",
        choices=("legacy", "single_only", "mixed_1_2", "two_only"),
        default="legacy",
        help=(
            "Scene population policy. single_only skips all inter-human pair "
            "testing; mixed_1_2 allows one or two humans; two_only requires "
            "exactly two. Explicit V2 modes cap the maximum at two humans."
        ),
    )
    parser.add_argument(
        "--max-scenes-per-room",
        type=int,
        default=0,
        help=(
            "Hard total mini-scene cap per room. Zero preserves the legacy "
            "independent single/multi quotas."
        ),
    )
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument("--motion-loop-mode", choices=("pingpong", "none"), default="pingpong")
    parser.add_argument("--frame-start", type=int, default=12)
    parser.add_argument("--frame-end", type=int, default=18)
    parser.add_argument("--spawn-yaw-sweep-deg", type=str, default="0")
    parser.add_argument("--extra-free-space-spawn-samples", type=int, default=0)
    parser.add_argument("--free-space-sampling-seed", type=int, default=0)
    parser.add_argument("--enable-rug-spawn-surfaces", action="store_true", default=False)
    parser.add_argument("--rug-spawn-samples-per-surface", type=int, default=1)
    parser.add_argument("--rug-support-margin-m", type=float, default=CAPSULE_RADIUS_M)
    parser.add_argument("--max-rug-support-reuse", type=int, default=1)
    parser.add_argument("--min-spawn-wall-clearance-m", type=float, default=MIN_HUMAN_WALL_CLEARANCE_M)
    parser.add_argument(
        "--min-spawn-obstacle-clearance-m",
        type=float,
        default=MIN_HUMAN_OBSTACLE_CLEARANCE_M,
    )
    parser.add_argument("--max-placement-attempts-per-motion", type=int, default=0)
    parser.add_argument("--max-valid-placements-per-motion", type=int, default=0)
    parser.add_argument("--max-valid-placements-per-room", type=int, default=0)
    parser.add_argument("--enable-spatial-camera-audit", action="store_true", default=False)
    parser.add_argument("--enable-spatial-camera-selection", action="store_true", default=False)
    parser.add_argument("--camera-distance-bins", type=str, default="0,1.5,3.0,999")
    parser.add_argument("--near-seam-threshold-deg", type=float, default=20.0)
    parser.add_argument("--spatial-diversity-weight", type=float, default=50.0)
    parser.add_argument("--distance-diversity-weight", type=float, default=4.0)
    parser.add_argument("--azimuth-diversity-weight", type=float, default=2.0)
    parser.add_argument("--seam-diversity-weight", type=float, default=2.0)
    parser.add_argument("--scale-diversity-weight", type=float, default=2.0)
    parser.add_argument("--multi-depth-weight", type=float, default=2.0)
    parser.add_argument(
        "--spatial-selection-mode",
        choices=("legacy", "erp"),
        default="legacy",
    )
    parser.add_argument("--motion-diversity-weight", type=float, default=1.0)
    parser.add_argument("--enable-spatial-dedup", action="store_true", default=False)
    parser.add_argument("--spatial-dedup-xy-threshold-m", type=float, default=0.3)
    parser.add_argument("--spatial-dedup-report-only", action="store_true", default=False)
    parser.add_argument(
        "--min-selected-spawn-configuration-distance-m",
        type=float,
        default=0.3,
        help=(
            "Minimum mean matched XY displacement between selected multi-human "
            "spawn configurations in the same room."
        ),
    )
    parser.add_argument(
        "--motion-set-mode",
        choices=("all", "starterpack_only", "training_full"),
        default=MOTION_SET_MODE,
    )
    parser.add_argument(
        "--starterpack-whitelist",
        type=Path,
        default=STARTERPACK_WHITELIST_PATH,
    )
    parser.add_argument(
        "--motion-whitelist",
        type=Path,
        default=None,
        help="Whitelist for constrained motion-set modes; overrides --starterpack-whitelist.",
    )
    parser.add_argument(
        "--allow-duplicate-motion-in-group",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--reject-human-scene-collisions",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--human-collision-radius-m", type=float, default=CAPSULE_RADIUS_M)
    parser.add_argument("--human-collision-sample-stride", type=int, default=1)
    parser.add_argument(
        "--min-human-wall-clearance-m",
        type=float,
        default=MIN_HUMAN_WALL_CLEARANCE_M,
    )
    parser.add_argument(
        "--min-human-obstacle-clearance-m",
        type=float,
        default=MIN_HUMAN_OBSTACLE_CLEARANCE_M,
    )
    parser.add_argument(
        "--human-bounds-xy-half-extent-m",
        type=float,
        default=HUMAN_BOUNDS_XY_HALF_EXTENT_M,
        help="Planner-side square half-extent used to approximate Unreal runtime human bounds in XY. Set 0 to disable.",
    )
    parser.add_argument("--human-bounds-z-min-m", type=float, default=HUMAN_BOUNDS_Z_MIN_M)
    parser.add_argument("--human-bounds-z-max-m", type=float, default=HUMAN_BOUNDS_Z_MAX_M)
    parser.add_argument("--audit-scenes-root", type=Path, default=None)
    parser.add_argument("--write-audited-manifests", action="store_true", default=False)
    args = parser.parse_args()

    # Keep legacy invocations unchanged, while making the explicit V2 modes
    # safe-by-default and self-consistent for both planner and renderer.
    if args.human_scene_mode == "single_only":
        args.min_human_count = 1
        args.max_human_count = 1
        args.max_two_human_per_room = 0
        if args.max_single_per_room <= 0:
            args.max_single_per_room = 5
        if args.max_scenes_per_room <= 0:
            args.max_scenes_per_room = 5
    elif args.human_scene_mode == "mixed_1_2":
        args.min_human_count = 1
        args.max_human_count = 2
        if args.max_single_per_room <= 0:
            args.max_single_per_room = 3
        if args.max_two_human_per_room <= 0:
            args.max_two_human_per_room = 2
        if args.max_scenes_per_room <= 0:
            args.max_scenes_per_room = 5
    elif args.human_scene_mode == "two_only":
        args.min_human_count = 2
        args.max_human_count = 2
        args.max_single_per_room = 0
        if args.max_two_human_per_room <= 0:
            args.max_two_human_per_room = 5
        if args.max_scenes_per_room <= 0:
            args.max_scenes_per_room = 5
    if args.max_scenes_per_room < 0:
        parser.error("--max-scenes-per-room must be >= 0")

    if args.audit_scenes_root is not None:
        aggregate = _audit_scenes_root_human_scene_collisions(
            args.audit_scenes_root,
            radius_m=args.human_collision_radius_m,
            sample_stride=args.human_collision_sample_stride,
            reject_human_scene_collisions=args.reject_human_scene_collisions,
            write_audited_manifests=args.write_audited_manifests,
            npz_root=args.npz_root,
            npz_trans_ground_axes=args.npz_trans_ground_axes,
            min_required_wall_clearance_m=args.min_human_wall_clearance_m,
            min_required_obstacle_clearance_m=args.min_human_obstacle_clearance_m,
            bounds_xy_half_extent_m=args.human_bounds_xy_half_extent_m,
            bounds_z_min_m=args.human_bounds_z_min_m,
            bounds_z_max_m=args.human_bounds_z_max_m,
        )
        aggregate_path = Path(args.audit_scenes_root) / "v3_human_scene_collision_audit_report.json"
        _write_json(aggregate_path, aggregate)
        print("scene | colliding_miniscenes | kept | rejected | room_collision_counts")
        for report in aggregate.get("scene_reports", []):
            print(
                f"{report.get('scene_name')} | {report.get('colliding_miniscene_count', 0)} | "
                f"{report.get('kept_miniscenes', 0)} | {report.get('rejected_miniscenes', 0)} | "
                f"{report.get('room_collision_counts', {})}"
            )
        print(f"Audit report: {aggregate_path}")
        return

    if args.metadata is None:
        raise RuntimeError("--metadata is required unless --audit-scenes-root is used")
    if args.output_dir is None:
        raise RuntimeError("--output-dir is required unless --audit-scenes-root is used")

    metadata = _load_metadata(args.metadata)
    planning_start_time = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    valid_single_path = args.output_dir / "valid_single_pairs_by_room.json"
    all_single_path = args.output_dir / "all_single_pair_results.json"
    valid_two_human_path = args.output_dir / "valid_two_human_groups_by_room.json"
    valid_multi_human_path = args.output_dir / "valid_multi_human_groups_by_room.json"
    failed_two_human_path = args.output_dir / "failed_two_human_near_misses.json"
    motion_set_ids_path = args.output_dir / "renderable_motion_ids.json"
    motion_set_filter_report_path = args.output_dir / "motion_set_manifest_filter_report.json"
    candidate_generation_diagnostics_path = args.output_dir / "candidate_generation_diagnostics.json"
    human_scene_collision_audit_report_path = args.output_dir / "human_scene_collision_audit_report.json"
    spawn_augmentation_report_path = args.output_dir / "spawn_augmentation_report.json"
    spatial_camera_audit_report_path = args.output_dir / "spatial_camera_audit_report.json"
    spatial_dedup_report_path = args.output_dir / "spatial_dedup_report.json"
    if args.motion_set_mode == "starterpack_only":
        manifest_path = args.output_dir / "bedlam360_infinigen_miniscenes_starterpack_only.json"
    elif args.motion_set_mode == "training_full":
        manifest_path = args.output_dir / "bedlam360_infinigen_miniscenes_training_full.json"
    else:
        manifest_path = args.output_dir / "bedlam360_infinigen_miniscenes.json"

    metadata, spawn_augmentation_report = _build_augmented_metadata(
        metadata,
        spawn_yaw_sweep_deg=args.spawn_yaw_sweep_deg,
        extra_free_space_spawn_samples=args.extra_free_space_spawn_samples,
        free_space_sampling_seed=args.free_space_sampling_seed,
        min_spawn_wall_clearance_m=args.min_spawn_wall_clearance_m,
        min_spawn_obstacle_clearance_m=args.min_spawn_obstacle_clearance_m,
        enable_rug_spawn_surfaces=args.enable_rug_spawn_surfaces,
        rug_spawn_samples_per_surface=args.rug_spawn_samples_per_surface,
        rug_support_margin_m=args.rug_support_margin_m,
        add_center_facing_yaws=args.add_center_facing_yaws,
        bedlam_forward_yaw_offset_deg=args.bedlam_forward_yaw_offset_deg,
    )
    _write_json(spawn_augmentation_report_path, spawn_augmentation_report)

    motion_whitelist_path = args.motion_whitelist
    if motion_whitelist_path is None:
        motion_whitelist_path = (
            TRAINING_WHITELIST_PATH
            if args.motion_set_mode == "training_full"
            else args.starterpack_whitelist
        )
    allowed_motion_ids, motion_set_report = _load_allowed_motion_ids(
        args.motion_set_mode,
        motion_whitelist_path,
    )
    camera_distance_bins_m = _parse_float_list(args.camera_distance_bins)
    _write_json(motion_set_ids_path, motion_set_report)

    if args.valid_single_json is not None or args.valid_two_human_json is not None:
        if args.valid_single_json is None or args.valid_two_human_json is None:
            raise RuntimeError(
                "--valid-single-json and --valid-two-human-json must be provided together"
            )
        saved_candidates = json.loads(Path(args.valid_single_json).read_text())
        expected_playback = {"frame_start": args.frame_start, "frame_end": args.frame_end, "motion_loop_mode": args.motion_loop_mode}
        if saved_candidates.get("proxy_contract") != proxy_geometry.CONTRACT or saved_candidates.get("proxy_playback") != expected_playback:
            raise ValueError("Candidate coordinate/timeline contract differs; recompute rather than re-admit historical geometry")
        _, valid_by_room = _load_valid_pairs_by_room(args.valid_single_json, "valid_pairs")
        _, valid_two_by_room = _load_valid_pairs_by_room(
            args.valid_two_human_json, "valid_two_human_groups"
        )
        if args.human_scene_mode == "single_only":
            valid_groups_by_room = {room_name: [] for room_name in valid_by_room}
            room_stats = {
                room_name: {
                    "valid_single_pairs": len(rows),
                    "valid_two_human_groups": 0,
                    "valid_multi_human_groups": 0,
                }
                for room_name, rows in valid_by_room.items()
            }
            valid_two_by_room = {room_name: [] for room_name in valid_by_room}
        else:
            valid_groups_by_room, room_stats = _expand_pair_groups_to_multi_groups(
                valid_by_room,
                valid_two_by_room,
                max_human_count=args.max_human_count,
                allow_duplicate_motion_in_group=args.allow_duplicate_motion_in_group,
            )
        prefilter_manifest = _build_miniscene_manifest(
            metadata,
            args.metadata,
            valid_by_room,
            valid_groups_by_room,
            args.max_single_per_room,
            args.max_two_human_per_room,
            args.frame_start,
            args.frame_end,
            min_human_count=args.min_human_count,
            max_human_count=args.max_human_count,
            selection_seed=args.selection_seed,
            allow_duplicate_motion_in_group=args.allow_duplicate_motion_in_group,
            motion_set_report={
                "motion_set_mode": "all",
                "source_path": None,
                "motion_id_count": None,
                "motion_ids": None,
                "motion_ids_by_identity": None,
            },
            interhuman_selection_weight=args.interhuman_selection_weight,
            interhuman_selection_target_m=args.interhuman_selection_target_m,
            rug_support_selection_weight=args.rug_support_selection_weight,
            max_rug_support_reuse=args.max_rug_support_reuse,
            max_selected_motion_usage_per_manifest=args.max_selected_motion_usage_per_manifest,
            max_selected_identity_usage_per_manifest=args.max_selected_identity_usage_per_manifest,
            min_selected_spawn_configuration_distance_m=args.min_selected_spawn_configuration_distance_m,
            max_scenes_per_room=args.max_scenes_per_room,
            human_scene_mode=args.human_scene_mode,
            motion_loop_mode=args.motion_loop_mode,
        )
        valid_by_room_before = dict(valid_by_room)
        valid_groups_by_room_before = dict(valid_groups_by_room)
        valid_by_room = _filter_valid_by_room_by_allowed_motion_ids(
            valid_by_room,
            allowed_motion_ids,
        )
        valid_two_by_room = _filter_valid_groups_by_room_by_allowed_motion_ids(
            valid_two_by_room,
            allowed_motion_ids,
        )
        valid_groups_by_room = _filter_valid_groups_by_room_by_allowed_motion_ids(
            valid_groups_by_room,
            allowed_motion_ids,
        )
        manifest = _build_miniscene_manifest(
            metadata,
            args.metadata,
            valid_by_room,
            valid_groups_by_room,
            args.max_single_per_room,
            args.max_two_human_per_room,
            args.frame_start,
            args.frame_end,
            min_human_count=args.min_human_count,
            max_human_count=args.max_human_count,
            selection_seed=args.selection_seed,
            allow_duplicate_motion_in_group=args.allow_duplicate_motion_in_group,
            motion_set_report=motion_set_report,
            enable_spatial_camera_selection=args.enable_spatial_camera_selection,
            distance_bins_m=camera_distance_bins_m,
            near_seam_threshold_deg=args.near_seam_threshold_deg,
            spatial_diversity_weight=args.spatial_diversity_weight,
            distance_diversity_weight=args.distance_diversity_weight,
            azimuth_diversity_weight=args.azimuth_diversity_weight,
            seam_diversity_weight=args.seam_diversity_weight,
            scale_diversity_weight=args.scale_diversity_weight,
            multi_depth_weight=args.multi_depth_weight,
            spatial_selection_mode=args.spatial_selection_mode,
            motion_diversity_weight=args.motion_diversity_weight,
            enable_spatial_dedup=args.enable_spatial_dedup,
            spatial_dedup_xy_threshold_m=args.spatial_dedup_xy_threshold_m,
            spatial_dedup_report_only=args.spatial_dedup_report_only,
            interhuman_selection_weight=args.interhuman_selection_weight,
            interhuman_selection_target_m=args.interhuman_selection_target_m,
            rug_support_selection_weight=args.rug_support_selection_weight,
            max_rug_support_reuse=args.max_rug_support_reuse,
            max_selected_motion_usage_per_manifest=args.max_selected_motion_usage_per_manifest,
            max_selected_identity_usage_per_manifest=args.max_selected_identity_usage_per_manifest,
            min_selected_spawn_configuration_distance_m=args.min_selected_spawn_configuration_distance_m,
            max_scenes_per_room=args.max_scenes_per_room,
            human_scene_mode=args.human_scene_mode,
            motion_loop_mode=args.motion_loop_mode,
        )
        manifest, human_scene_collision_audit_report = _audit_manifest_human_scene_collisions(
            metadata,
            manifest,
            output_dir=args.output_dir,
            radius_m=args.human_collision_radius_m,
            sample_stride=args.human_collision_sample_stride,
            reject_human_scene_collisions=args.reject_human_scene_collisions,
            npz_root=args.npz_root,
            npz_trans_ground_axes=args.npz_trans_ground_axes,
            min_required_wall_clearance_m=args.min_human_wall_clearance_m,
            min_required_obstacle_clearance_m=args.min_human_obstacle_clearance_m,
            bounds_xy_half_extent_m=args.human_bounds_xy_half_extent_m,
            bounds_z_min_m=args.human_bounds_z_min_m,
            bounds_z_max_m=args.human_bounds_z_max_m,
        )
        _write_json(manifest_path, manifest)
        _write_json(
            human_scene_collision_audit_report_path,
            human_scene_collision_audit_report,
        )
        _write_json(
            valid_two_human_path,
            _valid_two_human_groups_payload(
                args.metadata,
                metadata,
                valid_two_by_room,
                args.interhuman_mode,
                args.interhuman_shape,
                args.interhuman_margin_m,
                args.interhuman_capsule_radius_m,
                args.interhuman_window_frames,
            ),
        )
        _write_json(
            valid_multi_human_path,
            _valid_multi_human_groups_payload(
                args.metadata,
                metadata,
                valid_groups_by_room,
                args.interhuman_mode,
                args.interhuman_shape,
                args.interhuman_margin_m,
                args.interhuman_capsule_radius_m,
                args.interhuman_window_frames,
            ),
        )
        _write_json(
            motion_set_filter_report_path,
            _motion_set_manifest_filter_report(
                metadata,
                motion_set_report,
                prefilter_manifest,
                valid_by_room_before,
                valid_by_room,
                valid_groups_by_room_before,
                valid_groups_by_room,
                manifest,
                scene_collision_filter_report=None,
            ),
        )
        if args.enable_spatial_camera_audit or args.enable_spatial_camera_selection:
            _write_json(
                spatial_camera_audit_report_path,
                _spatial_camera_audit_report(
                    metadata,
                    valid_by_room,
                    manifest,
                    distance_bins_m=camera_distance_bins_m,
                    near_seam_threshold_deg=args.near_seam_threshold_deg,
                ),
            )
        if args.enable_spatial_dedup:
            _write_json(
                spatial_dedup_report_path,
                manifest.get("spatial_dedup_report") or {},
            )
        _print_manifest_summary(manifest)
        print("")
        print(f"renderable_motion_ids.json: {motion_set_ids_path}")
        print(f"motion_set_manifest_filter_report.json: {motion_set_filter_report_path}")
        if args.enable_spatial_camera_audit or args.enable_spatial_camera_selection:
            print(f"spatial_camera_audit_report.json: {spatial_camera_audit_report_path}")
        if args.enable_spatial_dedup:
            print(f"spatial_dedup_report.json: {spatial_dedup_report_path}")
        print(f"human_scene_collision_audit_report.json: {human_scene_collision_audit_report_path}")
        print(f"valid_two_human_groups_by_room.json: {valid_two_human_path}")
        print(f"valid_multi_human_groups_by_room.json: {valid_multi_human_path}")
        print(f"{manifest_path.name}: {manifest_path}")
        return

    explicit_motion_root_paths = _collect_motion_root_paths(args.motion_root, args.motion_root_dir)
    motion_root_paths, resolved_motion_root_report = _resolve_motion_root_paths(
        explicit_motion_root_paths,
        allowed_motion_ids,
        args.output_dir,
        args.motion_set_mode,
        max_motion_roots_tested=args.max_motion_roots_tested,
        motion_root_selection_seed=args.motion_root_selection_seed,
        prefer_identity_diversity=args.prefer_identity_diversity,
        npz_root=args.npz_root,
        npz_trans_ground_axes=args.npz_trans_ground_axes,
    )
    if not motion_root_paths:
        raise RuntimeError(
            "--motion-root-dir or at least one --motion-root is required unless "
            "--valid-single-json/--valid-two-human-json are provided. "
            "In constrained whitelist modes you can also omit them and use auto-export from NPZ."
        )
    motion_root_paths, motion_root_filter_report = _filter_motion_root_paths_by_allowed_ids(
        motion_root_paths,
        allowed_motion_ids,
    )
    motion_set_report["motion_root_filter"] = motion_root_filter_report
    motion_set_report["resolved_motion_root_report"] = resolved_motion_root_report

    smplx_skeleton_cache_dir = args.smplx_skeleton_cache_dir
    if smplx_skeleton_cache_dir is None and str(args.interhuman_shape) == "smplx_skeleton":
        smplx_skeleton_cache_dir = args.output_dir / "_smplx_collision_skeletons"

    motion_payloads, all_results, valid_by_room, geometry_cache = _build_single_pair_cache(
        metadata,
        motion_root_paths,
        max_placement_attempts_per_motion=args.max_placement_attempts_per_motion,
        max_valid_placements_per_motion=args.max_valid_placements_per_motion,
        max_valid_placements_per_room=args.max_valid_placements_per_room,
        placement_search_seed=args.placement_search_seed,
        spawn_yaw_prior_mode=args.spawn_yaw_prior_mode,
        spawn_yaw_near_wall_m=args.spawn_yaw_prior_near_wall_m,
        spawn_yaw_prior_top_k_per_room=args.spawn_yaw_prior_top_k_per_room,
        bedlam_forward_yaw_offset_deg=args.bedlam_forward_yaw_offset_deg,
        interhuman_shape=args.interhuman_shape,
        smplx_skeleton_cache_dir=smplx_skeleton_cache_dir,
        smplx_model_dir=args.smplx_model_dir,
        npz_root=args.npz_root,
        npz_trans_ground_axes=args.npz_trans_ground_axes,
        smplx_skeleton_batch_size=args.smplx_skeleton_batch_size,
        proxy_playback={"frame_start": args.frame_start, "frame_end": args.frame_end, "motion_loop_mode": args.motion_loop_mode},
    )
    (
        valid_by_room,
        geometry_cache,
        scene_collision_filter_report,
    ) = _filter_valid_pairs_by_human_scene_collision(
        metadata,
        all_results,
        valid_by_room,
        geometry_cache,
        radius_m=args.human_collision_radius_m,
        sample_stride=args.human_collision_sample_stride,
        reject_human_scene_collisions=args.reject_human_scene_collisions,
        min_required_wall_clearance_m=args.min_human_wall_clearance_m,
        min_required_obstacle_clearance_m=args.min_human_obstacle_clearance_m,
        bounds_xy_half_extent_m=args.human_bounds_xy_half_extent_m,
        bounds_z_min_m=args.human_bounds_z_min_m,
        bounds_z_max_m=args.human_bounds_z_max_m,
    )
    audited_all_results = list(scene_collision_filter_report.get("audited_results", all_results))
    if args.human_scene_mode == "single_only":
        # This is the important performance path: single-human scenes never
        # need the quadratic inter-human test or any clique construction.
        valid_two_by_room = {room_name: [] for room_name in valid_by_room}
        valid_groups_by_room = {room_name: [] for room_name in valid_by_room}
        failed_near_misses_by_room = {room_name: [] for room_name in valid_by_room}
        room_stats = {
            room_name: {
                "valid_single_pairs": len(rows),
                "attempted_two_human_pairs": 0,
                "valid_two_human_groups": 0,
                "valid_multi_human_groups": 0,
                "valid_group_count_by_human_count": {},
                "interhuman_shape": str(args.interhuman_shape),
                "required_threshold_policy": "disabled_for_single_human_mode",
            }
            for room_name, rows in valid_by_room.items()
        }
        print(
            "BEDLAM360 planner: single_only mode; skipped inter-human grouping",
            flush=True,
        )
    else:
        (
            valid_two_by_room,
            valid_groups_by_room,
            failed_near_misses_by_room,
            room_stats,
        ) = _build_multi_human_groups(
            valid_by_room,
            geometry_cache,
            interhuman_mode=args.interhuman_mode,
            interhuman_shape=args.interhuman_shape,
            interhuman_margin_m=args.interhuman_margin_m,
            interhuman_capsule_radius_m=args.interhuman_capsule_radius_m,
            interhuman_window_frames=args.interhuman_window_frames,
            near_miss_limit=args.near_miss_limit,
            max_human_count=args.max_human_count,
            allow_duplicate_motion_in_group=args.allow_duplicate_motion_in_group,
            max_interhuman_pair_attempts_per_room=args.max_interhuman_pair_attempts_per_room,
            target_interhuman_two_human_groups_per_room=args.target_interhuman_two_human_groups_per_room,
            max_multihuman_clique_combos_per_room_size=args.max_multihuman_clique_combos_per_room_size,
        )
    valid_groups_by_room, intra_scene_spawn_filter_report = _filter_groups_by_min_spawn_distance(
        valid_groups_by_room,
        args.min_selected_interhuman_spawn_distance_m,
    )
    valid_two_by_room = {
        room_name: [group for group in groups if len(group.get("humans", [])) == 2]
        for room_name, groups in valid_groups_by_room.items()
    }
    _write_json(args.output_dir / "intra_scene_spawn_distance_filter_report.json", intra_scene_spawn_filter_report)
    print(
        "BEDLAM360 planner: intra-scene spawn-distance filter "
        f"threshold_m={float(args.min_selected_interhuman_spawn_distance_m):.3f} "
        f"kept={sum(len(groups) for groups in valid_groups_by_room.values())}",
        flush=True,
    )
    prefilter_valid_by_room = dict(valid_by_room)
    prefilter_valid_groups_by_room = dict(valid_groups_by_room)
    prefilter_manifest = _build_miniscene_manifest(
        metadata,
        args.metadata,
        valid_by_room,
        valid_groups_by_room,
        args.max_single_per_room,
        args.max_two_human_per_room,
        args.frame_start,
        args.frame_end,
        min_human_count=args.min_human_count,
        max_human_count=args.max_human_count,
        selection_seed=args.selection_seed,
        allow_duplicate_motion_in_group=args.allow_duplicate_motion_in_group,
        motion_set_report={
            "motion_set_mode": "all",
            "source_path": None,
            "motion_id_count": None,
            "motion_ids": None,
            "motion_ids_by_identity": None,
        },
        enable_spatial_camera_selection=False,
        interhuman_selection_weight=args.interhuman_selection_weight,
        interhuman_selection_target_m=args.interhuman_selection_target_m,
        rug_support_selection_weight=args.rug_support_selection_weight,
        max_rug_support_reuse=args.max_rug_support_reuse,
        max_selected_motion_usage_per_manifest=args.max_selected_motion_usage_per_manifest,
        max_selected_identity_usage_per_manifest=args.max_selected_identity_usage_per_manifest,
        min_selected_spawn_configuration_distance_m=args.min_selected_spawn_configuration_distance_m,
        max_scenes_per_room=args.max_scenes_per_room,
        human_scene_mode=args.human_scene_mode,
        motion_loop_mode=args.motion_loop_mode,
    )
    valid_by_room = _filter_valid_by_room_by_allowed_motion_ids(
        valid_by_room,
        allowed_motion_ids,
    )
    valid_groups_by_room = _filter_valid_groups_by_room_by_allowed_motion_ids(
        valid_groups_by_room,
        allowed_motion_ids,
    )

    _write_json(
        valid_single_path,
        _valid_single_pairs_payload(args.metadata, metadata, valid_by_room,
            proxy_playback={"frame_start": args.frame_start, "frame_end": args.frame_end, "motion_loop_mode": args.motion_loop_mode}),
    )
    _write_json(
        all_single_path,
        _all_single_pair_results_payload(args.metadata, metadata, motion_payloads, audited_all_results),
    )
    _write_json(
        valid_two_human_path,
        _valid_two_human_groups_payload(
            args.metadata,
            metadata,
            valid_two_by_room,
            args.interhuman_mode,
            args.interhuman_shape,
            args.interhuman_margin_m,
            args.interhuman_capsule_radius_m,
            args.interhuman_window_frames,
        ),
    )
    _write_json(
        valid_multi_human_path,
        _valid_multi_human_groups_payload(
            args.metadata,
            metadata,
            valid_groups_by_room,
            args.interhuman_mode,
            args.interhuman_shape,
            args.interhuman_margin_m,
            args.interhuman_capsule_radius_m,
            args.interhuman_window_frames,
        ),
    )
    _write_json(
        failed_two_human_path,
        _failed_two_human_near_misses_payload(
            args.metadata,
            metadata,
            failed_near_misses_by_room,
            room_stats,
            args.interhuman_mode,
            args.interhuman_shape,
            args.interhuman_margin_m,
            args.interhuman_capsule_radius_m,
            args.interhuman_window_frames,
        ),
    )
    _write_json(
        candidate_generation_diagnostics_path,
        {
            **_candidate_generation_diagnostics(
            motion_set_report,
            resolved_motion_root_report,
            motion_payloads,
            audited_all_results,
            valid_by_room,
            valid_groups_by_room,
            scene_collision_filter_report,
            args.npz_root,
            ),
            "spawn_augmentation_report": spawn_augmentation_report,
            "planner_search_config": {
                "human_scene_mode": str(args.human_scene_mode),
                "max_scenes_per_room": int(args.max_scenes_per_room),
                "max_single_per_room": int(args.max_single_per_room),
                "max_two_human_per_room": int(args.max_two_human_per_room),
                "max_interhuman_pair_attempts_per_room": int(args.max_interhuman_pair_attempts_per_room),
                "target_interhuman_two_human_groups_per_room": int(args.target_interhuman_two_human_groups_per_room),
                "max_multihuman_clique_combos_per_room_size": int(args.max_multihuman_clique_combos_per_room_size),
                "spawn_yaw_sweep_deg": _parse_spawn_yaw_sweep_deg(args.spawn_yaw_sweep_deg),
                "extra_free_space_spawn_samples": int(args.extra_free_space_spawn_samples),
                "free_space_sampling_seed": int(args.free_space_sampling_seed),
                "min_spawn_wall_clearance_m": float(args.min_spawn_wall_clearance_m),
                "min_spawn_obstacle_clearance_m": float(args.min_spawn_obstacle_clearance_m),
                "max_placement_attempts_per_motion": int(args.max_placement_attempts_per_motion),
                "max_valid_placements_per_motion": int(args.max_valid_placements_per_motion),
                "max_valid_placements_per_room": int(args.max_valid_placements_per_room),
                "placement_search_seed": int(args.placement_search_seed),
                "spawn_yaw_prior_mode": str(args.spawn_yaw_prior_mode),
                "spawn_yaw_prior_near_wall_m": float(args.spawn_yaw_prior_near_wall_m),
                "spawn_yaw_prior_top_k_per_room": int(args.spawn_yaw_prior_top_k_per_room),
                "interhuman_shape": str(args.interhuman_shape),
                "interhuman_margin_m": float(args.interhuman_margin_m),
                "interhuman_window_frames": int(args.interhuman_window_frames),
                "interhuman_selection_weight": float(args.interhuman_selection_weight),
                "interhuman_selection_target_m": float(args.interhuman_selection_target_m),
                "rug_support_selection_weight": float(args.rug_support_selection_weight),
                "smplx_model_dir": str(args.smplx_model_dir),
                "smplx_skeleton_cache_dir": None
                if smplx_skeleton_cache_dir is None
                else str(smplx_skeleton_cache_dir),
                "smplx_skeleton_batch_size": int(args.smplx_skeleton_batch_size),
            },
            "planning_runtime_seconds": float(time.perf_counter() - planning_start_time),
        },
    )
    manifest = _build_miniscene_manifest(
        metadata,
        args.metadata,
        valid_by_room,
        valid_groups_by_room,
        args.max_single_per_room,
        args.max_two_human_per_room,
        args.frame_start,
        args.frame_end,
        min_human_count=args.min_human_count,
        max_human_count=args.max_human_count,
        selection_seed=args.selection_seed,
        allow_duplicate_motion_in_group=args.allow_duplicate_motion_in_group,
        motion_set_report=motion_set_report,
        enable_spatial_camera_selection=args.enable_spatial_camera_selection,
        distance_bins_m=camera_distance_bins_m,
        near_seam_threshold_deg=args.near_seam_threshold_deg,
        spatial_diversity_weight=args.spatial_diversity_weight,
        distance_diversity_weight=args.distance_diversity_weight,
        azimuth_diversity_weight=args.azimuth_diversity_weight,
        seam_diversity_weight=args.seam_diversity_weight,
        scale_diversity_weight=args.scale_diversity_weight,
        multi_depth_weight=args.multi_depth_weight,
        spatial_selection_mode=args.spatial_selection_mode,
        motion_diversity_weight=args.motion_diversity_weight,
        enable_spatial_dedup=args.enable_spatial_dedup,
        spatial_dedup_xy_threshold_m=args.spatial_dedup_xy_threshold_m,
        spatial_dedup_report_only=args.spatial_dedup_report_only,
        interhuman_selection_weight=args.interhuman_selection_weight,
        interhuman_selection_target_m=args.interhuman_selection_target_m,
        rug_support_selection_weight=args.rug_support_selection_weight,
        max_rug_support_reuse=args.max_rug_support_reuse,
        max_selected_motion_usage_per_manifest=args.max_selected_motion_usage_per_manifest,
        max_selected_identity_usage_per_manifest=args.max_selected_identity_usage_per_manifest,
        min_selected_spawn_configuration_distance_m=args.min_selected_spawn_configuration_distance_m,
        max_scenes_per_room=args.max_scenes_per_room,
        human_scene_mode=args.human_scene_mode,
        motion_loop_mode=args.motion_loop_mode,
    )
    manifest, human_scene_collision_audit_report = _audit_manifest_human_scene_collisions(
        metadata,
        manifest,
        output_dir=args.output_dir,
        radius_m=args.human_collision_radius_m,
        sample_stride=args.human_collision_sample_stride,
        reject_human_scene_collisions=False,
        npz_root=args.npz_root,
        npz_trans_ground_axes=args.npz_trans_ground_axes,
        min_required_wall_clearance_m=args.min_human_wall_clearance_m,
        min_required_obstacle_clearance_m=args.min_human_obstacle_clearance_m,
        bounds_xy_half_extent_m=args.human_bounds_xy_half_extent_m,
        bounds_z_min_m=args.human_bounds_z_min_m,
        bounds_z_max_m=args.human_bounds_z_max_m,
    )
    _write_json(manifest_path, manifest)
    _write_json(
        human_scene_collision_audit_report_path,
        human_scene_collision_audit_report,
    )
    _write_json(
        motion_set_filter_report_path,
        _motion_set_manifest_filter_report(
            metadata,
            motion_set_report,
            prefilter_manifest,
            prefilter_valid_by_room,
            valid_by_room,
            prefilter_valid_groups_by_room,
            valid_groups_by_room,
            manifest,
            scene_collision_filter_report=scene_collision_filter_report,
        ),
    )
    if args.enable_spatial_camera_audit or args.enable_spatial_camera_selection:
        _write_json(
            spatial_camera_audit_report_path,
            _spatial_camera_audit_report(
                metadata,
                valid_by_room,
                manifest,
                distance_bins_m=camera_distance_bins_m,
                near_seam_threshold_deg=args.near_seam_threshold_deg,
            ),
        )
    if args.enable_spatial_dedup:
        _write_json(
            spatial_dedup_report_path,
            manifest.get("spatial_dedup_report") or {},
        )

    _print_summary(
        metadata,
        motion_payloads,
        valid_by_room,
        valid_groups_by_room,
        failed_near_misses_by_room,
        room_stats,
    )
    print("")
    print(f"renderable_motion_ids.json: {motion_set_ids_path}")
    print(f"motion_set_manifest_filter_report.json: {motion_set_filter_report_path}")
    print(f"valid_single_pairs_by_room.json: {valid_single_path}")
    print(f"all_single_pair_results.json: {all_single_path}")
    print(f"valid_two_human_groups_by_room.json: {valid_two_human_path}")
    print(f"valid_multi_human_groups_by_room.json: {valid_multi_human_path}")
    print(f"failed_two_human_near_misses.json: {failed_two_human_path}")
    print(f"candidate_generation_diagnostics.json: {candidate_generation_diagnostics_path}")
    print(f"spawn_augmentation_report.json: {spawn_augmentation_report_path}")
    if args.enable_spatial_camera_audit or args.enable_spatial_camera_selection:
        print(f"spatial_camera_audit_report.json: {spatial_camera_audit_report_path}")
    if args.enable_spatial_dedup:
        print(f"spatial_dedup_report.json: {spatial_dedup_report_path}")
    print(f"human_scene_collision_audit_report.json: {human_scene_collision_audit_report_path}")
    print(f"{manifest_path.name}: {manifest_path}")
    _print_manifest_summary(manifest)


if __name__ == "__main__":
    main()
