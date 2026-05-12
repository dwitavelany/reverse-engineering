# =========================================================
# PYTEST UNIT TESTING
# =========================================================

import pytest
import joblib
import numpy as np

# =========================================================
# FIXTURE
# Load model once
# =========================================================

@pytest.fixture
def model():
    return joblib.load("iris_model.pkl")


# =========================================================
# TEST 1
# Check model loaded
# =========================================================

def test_model_loaded(model):
    assert model is not None


# =========================================================
# TEST 2
# Check prediction shape
# =========================================================

def test_prediction_shape(model):

    sample_data = np.array([
        [5.1, 3.5, 1.4, 0.2]
    ])

    prediction = model.predict(sample_data)

    assert len(prediction) == 1


# =========================================================
# TEST 3
# Zero-table test
# Known prediction
# =========================================================

def test_known_prediction(model):

    sample_data = np.array([
        [5.1, 3.5, 1.4, 0.2]
    ])

    prediction = model.predict(sample_data)

    # Expected Setosa = class 0
    assert prediction[0] == 0


# =========================================================
# TEST 4
# Probabilities sum to 1
# =========================================================

def test_probability_sum(model):

    sample_data = np.array([
        [6.0, 2.2, 5.0, 1.5]
    ])

    probabilities = model.predict_proba(sample_data)

    total_prob = probabilities[0].sum()

    assert total_prob == pytest.approx(1.0, abs=1e-6)


# =========================================================
# TEST 5
# Parameterized Testing
# =========================================================

@pytest.mark.parametrize(
    "sample_data, expected_class",
    [
        ([[5.1, 3.5, 1.4, 0.2]], 0),
        ([[6.0, 2.2, 5.0, 1.5]], 2),
        ([[5.9, 3.0, 4.2, 1.5]], 1),
    ]
)

def test_multiple_predictions(model, sample_data, expected_class):

    prediction = model.predict(sample_data)

    assert prediction[0] == expected_class