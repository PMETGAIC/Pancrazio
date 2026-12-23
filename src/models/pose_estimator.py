import numpy as np
from arslabrobotics.filters import (
    ButterworthFilter,
    Chebysev1Filter,
    Chebysev2Filter,
)
from rtmlib import Body, PoseTracker, Wholebody, draw_skeleton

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


class HPE_model:
    def __init__(
        self,
        mode: str = "whole_light",
        device: str = "cpu",
        backend: str = "onnxruntime",
        draw: bool = False,
        filter_type: str | None = "cheb1",
        filter_cfg: dict | None = None,
        filter_enabled=False,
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

    def _apply_filter(self, keypoints: np.ndarray) -> np.ndarray:
        kpts = np.array(keypoints, dtype=float, copy=True)
        if kpts.size == 0:
            return kpts
        n_kpts = kpts.shape[1]
        if self._filters is None:
            self._filters = [
                [self._filter_fn(self._filter_cfg) for _ in range(2)]
                for _ in range(n_kpts)
            ]
        for k in range(n_kpts):
            kpts[0, k, 0] = self._filters[k][0].evaluate(kpts[0, k, 0])
            kpts[0, k, 1] = self._filters[k][1].evaluate(kpts[0, k, 1])
        return kpts

    def predict(self, frame):
        keypoints, scores = self._model(frame)
        if self._filter_fn is not None and self.filter_enabled == True:
            keypoints = self._apply_filter(keypoints)
        if self.draw:
            return (
                draw_skeleton(img=frame, keypoints=keypoints, scores=scores),
                keypoints,
                scores,
            )
        return frame, keypoints, scores
