import time


def latency_ms(start):
    return round((time.perf_counter() - start) * 1000, 3)
