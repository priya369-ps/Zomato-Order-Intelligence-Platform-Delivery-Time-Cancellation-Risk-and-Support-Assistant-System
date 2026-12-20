def passes_release_gate(metrics, minimum=0.0):
    return all(float(value) >= minimum for value in metrics.values())
