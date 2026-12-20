"""End-to-end closed loop using only driftwise.core (SPEC section 8).

train -> register -> promote -> serve -> drifted traffic -> drift detected ->
ground truth -> retrain on reference + production -> fair gate -> promote.
"""

from __future__ import annotations

import pandas as pd
import pytest

from driftwise.core import (
    CHAMPION,
    PREVIOUS,
    PromotionPolicy,
    RegistryClient,
    TrainConfig,
    build_training_frame,
    compute_drift,
    decide,
    evaluate,
    generate_traffic,
    label_with_noise,
    load_builtin,
    train,
)

pytestmark = pytest.mark.integration


def test_closed_loop_recovers_from_drift(registry: RegistryClient) -> None:
    name = "iris-loop"
    reference, schema = load_builtin("iris")
    config = TrainConfig(hyperparams={"n_estimators": 50}, seed=0)

    # 1. Train on the reference data, register, promote (no champion yet).
    first = train(reference, schema, config)
    v1 = registry.log_training_run(name, first, schema, tags={"trigger": "seed"})
    gate = decide(first.metrics, None, PromotionPolicy())
    assert gate.reason == "no_champion"
    registry.promote(name, v1.version, actor="system", reason=gate.reason)

    # 2. Serve drifted production traffic: petal measurements shift (sensor drift),
    #    the true species of each flower does not.
    drifted = ["petal_length", "petal_width"]
    traffic = generate_traffic(
        reference, schema, 600, drift=0.8, drift_features=drifted, seed=1, include_target=True
    )
    champion = registry.load_model(name, CHAMPION)
    predictions = champion.predict(traffic[schema.feature_names])

    # 3. Monitor: drift on the shifted features, and on the predicted classes.
    report = compute_drift(
        reference,
        traffic,
        schema,
        reference_predictions=reference[schema.target].tolist(),
        current_predictions=predictions.tolist(),
    )
    assert report.dataset_drift
    assert set(report.drifted_features) == set(drifted)
    assert report.prediction_drift is not None
    assert report.prediction_drift.drifted

    # 4. Ground truth arrives (5 % label noise); the champion has degraded.
    feedback = traffic[schema.feature_names].copy()
    feedback[schema.target] = label_with_noise(traffic, None, schema, noise=0.05, seed=2)
    champion_live = evaluate(champion, feedback, schema)
    assert champion_live["accuracy"] < 0.8

    # 5. Learn: retrain on reference + labeled production rows.
    frame = build_training_frame(reference, feedback, schema, max_feedback_fraction=0.7)
    assert (frame["_source"] == "production").sum() == 350
    candidate = train(frame, schema, config)
    assert candidate.n_production_rows > 0
    v2 = registry.log_training_run(name, candidate, schema, tags={"trigger": "drift"})

    # 6. Fair gate: score the champion on the candidate's own held-out split.
    champion_on_test = evaluate(champion, candidate.test_df, schema)
    decision = decide(candidate.metrics, champion_on_test, PromotionPolicy(min_delta=0.01))
    assert decision.reason == "beats_champion", decision.message
    registry.promote(name, v2.version, actor="system", reason=decision.reason)

    # 7. The new champion handles fresh drifted traffic well; v1 is the rollback target.
    fresh = generate_traffic(
        reference, schema, 400, drift=0.8, drift_features=drifted, seed=3, include_target=True
    )
    new_champion = registry.load_model(name)
    new_live = evaluate(new_champion, fresh, schema)
    assert new_live["accuracy"] > evaluate(champion, fresh, schema)["accuracy"] + 0.15
    assert registry.get_alias(name, PREVIOUS).version == v1.version  # type: ignore[union-attr]
    assert registry.get_version(name, v2.version).trigger == "drift"
    assert isinstance(fresh, pd.DataFrame)
