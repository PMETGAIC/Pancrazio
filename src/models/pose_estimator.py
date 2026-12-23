import numpy as np
import rerun as rr
from arslabrobotics.filters import (
    ButterworthFilter,
    Chebysev1Filter,
    Chebysev2Filter,
)
from rtmlib import Body, PoseTracker, Wholebody, draw_skeleton
from rtmlib.visualization import coco17, coco133

REGISTRY = {
    "whole_light": lambda d, b: Wholebody(mode="lightweight", backend=b, device=d),
    "whole_bal": lambda d, b: Wholebody(mode="balanced", backend=b, device=d),
    "whole_perf": lambda d, b: Wholebody(mode="performance", backend=b, device=d),
    "whole_track": lambda d, b: PoseTracker(
        Wholebody, det_frequency=10, mode="lightweight", backend=b, device=d
    ),
    "body_bal": lambda d, b: Body(mode="balanced", backend=b, device=d),
}

FILTERS = {
    "cheb1": lambda c: Chebysev1Filter(
        c["order"], c["typ"], c["ripple"], c["fcuts"], c["fsamp"]
    ),
    "cheb2": lambda c: Chebysev2Filter(
        c["order"], c["typ"], c["att"], c["fcuts"], c["fsamp"]
    ),
    "butter": lambda c: ButterworthFilter(c["order"], c["typ"], c["fcuts"], c["fsamp"]),
}


_TORSO_REF_BONES: tuple[tuple[int, int, float], ...] = (
    (5, 6, 0.40),  # left_shoulder - right_shoulder
    (11, 12, 0.30),  # left_hip - right_hip
    (5, 11, 0.52),  # left_shoulder - left_hip
    (6, 12, 0.52),  # right_shoulder - right_hip
)

# (parent, child, length_m, default_z_sign in RDF: -1 towards camera, +1 away)
_LIMB_TREE: tuple[tuple[int, int, float, float], ...] = (
    (5, 7, 0.30, -1.0),  # left upper arm
    (7, 9, 0.26, -1.0),  # left forearm
    (6, 8, 0.30, -1.0),  # right upper arm
    (8, 10, 0.26, -1.0),  # right forearm
    (11, 13, 0.43, -1.0),  # left thigh
    (13, 15, 0.42, 1.0),  # left shin
    (12, 14, 0.43, -1.0),  # right thigh
    (14, 16, 0.42, 1.0),  # right shin
)

_COCO133_GROUPS: tuple[tuple[int, slice], ...] = (
    (15, slice(17, 20)),  # left foot -> left_ankle
    (16, slice(20, 23)),  # right foot -> right_ankle
    (0, slice(23, 91)),  # face -> nose
    (9, slice(91, 112)),  # left hand -> left_wrist
    (10, slice(112, 133)),  # right hand -> right_wrist
)

_HANDS = {"left": slice(91, 112), "right": slice(112, 133)}

class HPE_model:
    def __init__(
        self,
        mode: str = "whole_light",
        device: str = "cpu",
        backend: str = "onnxruntime",
        draw: bool = False,
        filter_type: str | None = "cheb1",
        filter_cfg: dict | None = None,
        filter_enabled: bool = False,
        skeleton_plot: bool = False,
        focal_length: float = 600.0,
        ref_depth: float = 2.0,
        bone_lengths: dict[tuple[int, int], float] | None = None,
    ):
        print("Inizializzazione del modello di pose estimation")
        print(
            f"Parametri -> mode: {mode} | device: {device} | backend: {backend} | draw: {draw} | filter: {filter_type}"
        )
        if mode not in REGISTRY:
            raise ValueError(f"Modello non valido. Scegli tra: {list(REGISTRY)}")
        self._model = REGISTRY[mode](device, backend)
        self.draw = draw
        self._filter_fn = (
            FILTERS.get(filter_type.lower(), FILTERS["butter"]) if filter_type else None
        )
        self._filter_cfg = filter_cfg or {
            "order": 2,
            "typ": "lowpass",
            "ripple": 0.5,
            "att": 40,
            "fcuts": 6.0,
            "fsamp": 15.0,
        }
        self._filters = None
        self.filter_enabled = filter_enabled
        self.skeleton_plot = skeleton_plot
        self.focal_length = float(focal_length)
        self.ref_depth = float(ref_depth)
        self._bone_lengths = dict(bone_lengths) if bone_lengths else {}
        self._last_scale: float | None = None

    def _apply_filter(self, keypoints: np.ndarray) -> np.ndarray:
        kpts = np.array(keypoints, dtype=float, copy=True)
        if kpts.size == 0:
            return kpts
        n_kpts = kpts.shape[1]
        n_dims = kpts.shape[2]
        if (
            self._filters is None
            or len(self._filters) != n_kpts
            or len(self._filters[0]) != n_dims
        ):
            self._filters = [
                [self._filter_fn(self._filter_cfg) for _ in range(n_dims)]
                for _ in range(n_kpts)
            ]
        for k in range(n_kpts):
            for d in range(n_dims):
                kpts[0, k, d] = self._filters[k][d].evaluate(kpts[0, k, d])
        return kpts

    @staticmethod
    def _hand_pose(kpts: np.ndarray, arm: str, scale: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
        h = kpts[_HANDS[arm]]
        center = h[[0, 5, 9, 17]].mean(axis=0) * scale
        x = h[9] - h[0]
        x /= np.linalg.norm(x) + 1e-8
        v = (h[17] - h[5]) if arm == "left" else (h[5] - h[17])
        z = np.cross(x, v)
        z /= np.linalg.norm(z) + 1e-8
        return center, np.column_stack([x, np.cross(z, x), z])

    def _plot_skeleton(
        self, keypoints: np.ndarray, scores: np.ndarray, thr: float = 0.3
    ) -> None:
        if not self.skeleton_plot:
            return
        if keypoints.size == 0:
            return
        pts = np.asarray(keypoints[0], dtype=float)
        sc = np.asarray(scores[0], dtype=float)
        if pts.shape[1] == 2:
            pts = np.c_[pts, np.zeros(len(pts))]
        if not hasattr(self, "_edges"):
            rr.init("HPE_3D", spawn=True)
            rr.log("skeleton", rr.ViewCoordinates.RDF, static=True)
            sk = coco133 if len(pts) == 133 else coco17
            n2i = {v["name"]: k for k, v in sk["keypoint_info"].items()}
            self._edges = [
                (n2i[v["link"][0]], n2i[v["link"][1]])
                for v in sk["skeleton_info"].values()
            ]
        rr.log("skeleton/pts", rr.Points3D(pts[sc >= thr]))
        lines = [
            [pts[i], pts[j]] for i, j in self._edges if sc[i] >= thr and sc[j] >= thr
        ]
        rr.log("skeleton/bones", rr.LineStrips3D(lines))

    def _bone_length(self, a: int, b: int, default: float) -> float:
        return self._bone_lengths.get((a, b), self._bone_lengths.get((b, a), default))

    def _estimate_z(
        self,
        keypoints: np.ndarray,
        scores: np.ndarray | None = None,
        thr: float = 0.3,
    ) -> np.ndarray:
        kpts = np.asarray(keypoints, dtype=float)
        if kpts.size == 0:
            if kpts.ndim >= 1 and kpts.shape[-1] == 2:
                return np.empty((*kpts.shape[:-1], 3), dtype=float)
            return kpts
        if kpts.ndim != 3 or kpts.shape[2] != 2:
            return kpts

        n_persons, n_kpts, _ = kpts.shape
        out = np.zeros((n_persons, n_kpts, 3), dtype=float)
        out[..., :2] = kpts
        sc_arr = np.asarray(scores, dtype=float) if scores is not None else None

        for p in range(n_persons):
            pts = kpts[p]
            valid = np.all(np.isfinite(pts), axis=1) & np.any(pts != 0.0, axis=1)
            if sc_arr is not None and p < len(sc_arr):
                valid &= sc_arr[p] >= thr

            # Estimate pixel-per-meter scale from least-foreshortened torso bone
            scales = []
            for a, b, default_len in _TORSO_REF_BONES:
                if a < n_kpts and b < n_kpts and valid[a] and valid[b]:
                    d_2d = float(np.linalg.norm(pts[b] - pts[a]))
                    length_m = self._bone_length(a, b, default_len)
                    if d_2d > 1e-3 and length_m > 0.0:
                        scales.append(d_2d / length_m)

            if scales:
                scale = float(max(scales))
                if p == 0:
                    self._last_scale = scale
            elif self._last_scale is not None:
                scale = self._last_scale
            else:
                scale = self.focal_length / self.ref_depth

            # Root depth in pixel units (RDF: <0 closer than ref_depth, >0 farther)
            z_root = self.focal_length - self.ref_depth * scale
            z = np.full(n_kpts, z_root, dtype=float)

            # Slight forward offset for head front keypoints (nose, eyes)
            if n_kpts > 0 and valid[0]:
                z[0] = z_root - 0.10 * scale
            for eye_idx in (1, 2):
                if n_kpts > eye_idx and valid[eye_idx]:
                    z[eye_idx] = z_root - 0.08 * scale

            # Propagate relative depth along limbs via geometric foreshortening
            for parent, child, default_len, sign in _LIMB_TREE:
                if parent >= n_kpts or child >= n_kpts:
                    continue
                if valid[parent] and valid[child]:
                    length_px = scale * self._bone_length(parent, child, default_len)
                    d_2d = float(np.linalg.norm(pts[child] - pts[parent]))
                    dz = sign * float(
                        np.sqrt(max(0.0, length_px * length_px - d_2d * d_2d))
                    )
                    z[child] = z[parent] + dz
                else:
                    z[child] = z[parent]

            # Propagate anchor depth to fine-grained COCO-WholeBody groups
            if n_kpts >= 133:
                for anchor, group_slice in _COCO133_GROUPS:
                    z[group_slice] = z[anchor]

            out[p, :, 2] = z

        return out

    def predict(self, frame):
        keypoints, scores = self._model(frame)
        if keypoints.ndim == 3 and keypoints.shape[2] == 2:
            keypoints = self._estimate_z(keypoints, scores)
        if self._filter_fn is not None and self.filter_enabled:
            keypoints = self._apply_filter(keypoints)
        if self.draw:
            self._plot_skeleton(keypoints, scores)
            return (
                draw_skeleton(img=frame, keypoints=keypoints[..., :2], scores=scores),
                keypoints,
                scores,
            )
        self._plot_skeleton(keypoints, scores)
        return frame, keypoints, scores
