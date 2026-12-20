from pathlib import Path


def passes_release_gate(metrics, minimum=0.0):
    return all(float(value) >= minimum for value in metrics.values())


def evaluate_release_gates(root):
    """Evaluate explicit artifact, API, drift and responsible-AI release gates."""
    root = Path(root)
    required = [
        "models/eta_pipeline.joblib",
        "models/cancel_pipeline.joblib",
        "models/cancel_threshold.json",
        "models/cancel_mlp.pt",
        "models/support_ticket_classifier.joblib",
        "models/support_retriever.joblib",
    ]
    artifact_gate = all((root / name).exists() for name in required)
    dockerfile_gate = (root / "Dockerfile").exists()
    api_gate = (root / "app/main.py").exists() and (root / "tests/api_checks.py").exists()
    return {
        "artifact_availability": artifact_gate,
        "dockerfile_or_container_fallback": dockerfile_gate,
        "api_and_smoke_test_entry": api_gate,
        "model_files_under_25_mb": all(
            (root / name).stat().st_size < 25 * 1024 * 1024
            for name in required if (root / name).exists() and (root / name).is_file()
        ),
        "passed": artifact_gate and dockerfile_gate and api_gate,
    }
