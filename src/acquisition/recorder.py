import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path

import cv2


class Recorder:
    def __init__(
        self,
        filepath,
        mode="csv",
        channels=None,
        fps=15.0,
        codec="mp4v",
        metadata=None,
        buffer_size=150,
        enabled=True,
        prefix="run",
    ):
        if mode not in ("csv", "video", "both"):
            raise ValueError("mode must be 'csv', 'video', or 'both'")
        self.root_dir = Path(filepath)
        self.prefix = prefix
        self.mode = mode
        self.channels = list(channels or [])
        self.fps = fps
        self.codec = codec
        self.metadata = dict(metadata or {})
        self.buffer_size = buffer_size
        self.enabled = enabled
        self.run_id = None
        self.run_dir = None
        self.basepath = None
        self._buf, self._t0, self._frame_idx = [], None, 0
        self._file = self._writer = self._vid = None

    def _next_run_id(self):
        pattern = re.compile(rf"^{re.escape(self.prefix)}_(\d+)$")
        ids = []
        if self.root_dir.exists():
            for d in self.root_dir.iterdir():
                if d.is_dir():
                    m = pattern.match(d.name)
                    if m:
                        ids.append(int(m.group(1)))
        return f"{self.prefix}_{max(ids, default=0) + 1:04d}"

    def start(self):
        if not self.enabled:
            return
        self.run_id = self._next_run_id()
        self.run_dir = self.root_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.basepath = self.run_dir / self.run_id

        meta = {
            "run_id": self.run_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            **self.metadata,
        }
        self.basepath.with_suffix(".meta.json").write_text(
            json.dumps(meta, indent=2, default=str)
        )

        self._file = self.basepath.with_suffix(".csv").open("w", newline="")
        self._writer = csv.writer(self._file)
        cols = ["t_s"]
        if self.mode in ("video", "both"):
            cols.append("frame_idx")
        if self.mode in ("csv", "both"):
            cols.extend(self.channels)
        cols.append("tag")
        self._writer.writerow(cols)
        self._t0 = time.perf_counter()

    def _init_video(self, frame):
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self._vid = cv2.VideoWriter(
            str(self.basepath.with_suffix(".mp4")), fourcc, self.fps, (w, h), True
        )

    def record(self, values=None, frame=None, timestamp=None, tag=""):
        if not self.enabled or self._writer is None:
            return
        t = (time.perf_counter() - self._t0) if timestamp is None else timestamp
        row = [t]
        if self.mode in ("video", "both"):
            if frame is not None:
                img = (
                    cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                    if frame.ndim == 2
                    else frame
                )
                if self._vid is None:
                    self._init_video(img)
                self._vid.write(img)
                row.append(self._frame_idx)
                self._frame_idx += 1
            else:
                row.append("")
        if self.mode in ("csv", "both"):
            vals = (
                []
                if values is None
                else (
                    list(values)
                    if hasattr(values, "__iter__")
                    and not isinstance(values, (str, bytes))
                    else [values]
                )
            )
            row.extend(vals)
        row.append(tag)
        self._buf.append(row)
        if len(self._buf) >= self.buffer_size:
            self.flush()

    def flush(self):
        if self._writer and self._buf:
            self._writer.writerows(self._buf)
            self._file.flush()
            self._buf.clear()

    def stop(self):
        self.flush()
        if self._file:
            self._file.close()
            self._file = self._writer = None
        if self._vid:
            self._vid.release()
            self._vid = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
