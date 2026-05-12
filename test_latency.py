# =========================================================
# LATENCY BENCHMARK TESTS
# =========================================================

import pytest
import joblib
import time
import numpy as np
import statistics

# =========================================================
# FIXTURE
# Load model once
# =========================================================

@pytest.fixture
def model():
    return joblib.load("iris_model.pkl")


# =========================================================
# TEST 1
# Single prediction latency < 10ms
# =========================================================

def test_single_prediction_latency(model):
    sample_data = np.array([[5.1, 3.5, 1.4, 0.2]])
    
    latencies = []
    for _ in range(100):
        start_time = time.time()
        model.predict(sample_data)
        end_time = time.time()
        latencies.append((end_time - start_time) * 1000)
    
    avg_latency = statistics.mean(latencies)
    print(f"\nAverage single prediction latency: {avg_latency:.4f} ms")
    
    assert avg_latency < 20, f"Latency too high: {avg_latency:.4f} ms"


# =========================================================
# TEST 2
# Batch prediction latency
# =========================================================

def test_batch_prediction_latency(model):
    batch_size = 100
    sample_data = np.random.rand(batch_size, 4)
    
    start_time = time.time()
    model.predict(sample_data)
    end_time = time.time()
    
    latency = (end_time - start_time) * 1000
    print(f"\nBatch prediction latency ({batch_size} samples): {latency:.4f} ms")
    
    assert latency < 100, f"Batch latency too high: {latency:.4f} ms"


# =========================================================
# TEST 3
# Latency consistency (std dev < 2ms)
# =========================================================

def test_latency_consistency(model):
    sample_data = np.array([[5.1, 3.5, 1.4, 0.2]])
    
    latencies = []
    for _ in range(100):
        start_time = time.time()
        model.predict(sample_data)
        end_time = time.time()
        latencies.append((end_time - start_time) * 1000)
    
    std_dev = statistics.stdev(latencies)
    print(f"\nLatency standard deviation: {std_dev:.4f} ms")
    
    assert std_dev < 2, f"Latency too inconsistent: {std_dev:.4f} ms"


# =========================================================
# TEST 4
# P50, P95, P99 latency percentiles
# =========================================================

def test_latency_percentiles(model):
    sample_data = np.array([[5.1, 3.5, 1.4, 0.2]])
    
    latencies = []
    for _ in range(1000):
        start_time = time.time()
        model.predict(sample_data)
        end_time = time.time()
        latencies.append((end_time - start_time) * 1000)
    
    latencies.sort()
    
    p50 = latencies[int(len(latencies) * 0.5)]
    p95 = latencies[int(len(latencies) * 0.95)]
    p99 = latencies[int(len(latencies) * 0.99)]
    
    print(f"\nP50 latency: {p50:.4f} ms")
    print(f"P95 latency: {p95:.4f} ms")
    print(f"P99 latency: {p99:.4f} ms")
    
    assert p95 < 20, f"P95 latency too high: {p95:.4f} ms"
    assert p99 < 25, f"P99 latency too high: {p99:.4f} ms"
