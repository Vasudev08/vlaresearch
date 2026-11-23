"""Cost-map providers for the planning server: hand-written rules or the learned model.

    scorer = Scorer('rules')                          # old checker's rules, as a cost map
    scorer = Scorer('affordance/models/affordance.onnx')   # learned model (onnxruntime, CPU)
    cost = scorer(height, known)        # (21, 21); a path is unsafe if its worst cell >= scorer.threshold

The learned model's threshold comes from metrics.json next to the .onnx file (chosen on the
validation terrain by train.py); the rules use their designed threshold of 1.0.
"""
import json
from pathlib import Path

import numpy as np

from costmap import rule_costmap


class Scorer:
    def __init__(self, kind, threshold=None):
        self.kind = kind
        if kind == 'rules':
            self.name, self.threshold, self.session = 'rules', 1.0, None
        else:
            import onnxruntime as ort   # only needed for the learned model
            path = Path(kind)
            self.session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
            metrics = path.with_name('metrics.json')
            self.threshold = (json.loads(metrics.read_text()).get('threshold_model', 0.5)
                              if metrics.exists() else 0.5)
            self.name = 'learned'
        if threshold is not None:
            self.threshold = float(threshold)

    def __call__(self, height, known):
        height = np.asarray(height, np.float32)
        known = np.asarray(known, np.float32)
        if self.session is None:
            return rule_costmap(height, known)
        x = np.stack([height * known, known])[None].astype(np.float32)
        return self.session.run(None, {'height_known': x})[0][0]
