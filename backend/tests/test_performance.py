"""Performance smoke: valuation latency budget."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient


def test_valuation_p95_latency_under_500ms(client: TestClient, car_payload: dict) -> None:
    """Warm p95 latency for single valuations must stay under 500ms."""
    response = client.post("/api/v1/valuations", json={"car": car_payload})
    assert response.status_code == 200

    durations = []
    for _ in range(20):
        start = time.perf_counter()
        response = client.post("/api/v1/valuations", json={"car": car_payload})
        durations.append(time.perf_counter() - start)
        assert response.status_code == 200

    durations.sort()
    p95 = durations[int(len(durations) * 0.95) - 1]
    assert p95 < 0.5, f"p95 latency {p95:.3f}s exceeds 500ms budget"
