import json

import pytest

from app.ml.confidence import PiecewiseLinearCalibrator, resolve_confidence


class TestFromJsonFile:
    def test_loads_and_applies_knots(self, tmp_path):
        path = tmp_path / "calibration.json"
        path.write_text(json.dumps([[0.0, 0.0], [0.5, 0.2], [1.0, 1.0]]))
        cal = PiecewiseLinearCalibrator.from_json_file(path)
        assert cal(0.5) == pytest.approx(0.2)
        assert cal(0.75) == pytest.approx(0.6)  # interpolated between (0.5,0.2) and (1.0,1.0)

    def test_accepts_path_as_string(self, tmp_path):
        path = tmp_path / "calibration.json"
        path.write_text(json.dumps([[0.0, 0.1], [1.0, 0.9]]))
        cal = PiecewiseLinearCalibrator.from_json_file(str(path))
        assert cal(0.0) == pytest.approx(0.1)

    def test_resolve_confidence_uses_loaded_calibrator(self, tmp_path):
        # a calibrator that halves everything — proof the loaded curve, not
        # the identity default, is actually applied end-to-end
        path = tmp_path / "calibration.json"
        path.write_text(json.dumps([[0.0, 0.0], [1.0, 0.5]]))
        cal = PiecewiseLinearCalibrator.from_json_file(path)
        assert resolve_confidence(0.8, None, cal) == pytest.approx(0.4)
