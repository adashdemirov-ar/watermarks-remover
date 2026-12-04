import io
import json

import text_detectors


class _Response:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


def test_gptzero_unavailable_without_key(monkeypatch):
    monkeypatch.delenv("GPTZERO_API_KEY", raising=False)
    detector = text_detectors.GPTZeroTextDetector()
    assert detector.available() is False
    report = detector.detect("This is a test.")
    assert report["available"] is False
    assert "GPTZERO_API_KEY" in report["error"]


def test_gptzero_posts_text_and_normalizes_result(monkeypatch):
    monkeypatch.setenv("GPTZERO_API_KEY", "test-secret")
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["key"] = request.get_header("X-api-key")
        seen["body"] = json.loads(request.data.decode("utf-8"))
        seen["timeout"] = timeout
        return _Response({
            "version": "test-version",
            "documents": [{
                "predicted_class": "mixed",
                "class_probabilities": {"human": 0.1, "ai": 0.4, "mixed": 0.5},
                "confidence_category": "high",
                "result_message": "Possible AI passages found.",
            }],
        })

    monkeypatch.setattr(text_detectors.urllib.request, "urlopen", fake_urlopen)
    report = text_detectors.GPTZeroTextDetector().detect("Salam dünya. Hello world.")
    assert seen["url"] == "https://api.gptzero.me/v2/predict/text"
    assert seen["key"] == "test-secret"
    assert seen["body"]["document"] == "Salam dünya. Hello world."
    assert report["available"] is True
    assert report["predicted_class"] == "mixed"
    assert report["class_probabilities"]["ai"] == 0.4
    assert "Azerbaijani-specific validation" in report["note"]


def test_gptzero_rejects_over_api_character_limit(monkeypatch):
    monkeypatch.setenv("GPTZERO_API_KEY", "test-secret")
    report = text_detectors.GPTZeroTextDetector().detect("x" * 150_001)
    assert report["available"] is False
    assert "150,000" in report["error"]
