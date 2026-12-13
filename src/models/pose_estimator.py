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


class HPE_model:
    def __init__(
        self,
        mode: str = "whole_light",
        device: str = "cpu",
        backend: str = "onnxruntime",
        draw: bool = False,
    ):
        print("Inizializzazione del modello di pose estimation")
        print(
            f"Parametri -> mode: {mode} | device: {device} | backend: {backend} | draw: {draw}"
        )
        if mode not in REGISTRY:
            raise ValueError(f"Modello non valido. Scegli tra: {list(REGISTRY)}")
        self._model = REGISTRY[mode](device, backend)
        self.draw = draw

    def predict(self, frame):
        keypoints, scores = self._model(frame)
        if self.draw:
            return (
                draw_skeleton(img=frame, keypoints=keypoints, scores=scores),
                keypoints,
                scores,
            )
        return frame, keypoints, scores
