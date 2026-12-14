import pytest

from scripts.aggregate_results import group, render_md, summarize


def test_summarize_uses_population_standard_deviation():
    mean, sd = summarize([1.0, 2.0, 3.0])
    assert mean == pytest.approx(2.0)
    assert sd == pytest.approx((2.0 / 3.0) ** 0.5)


def test_aggregation_never_mixes_protocol_or_metric_level():
    records = [
        {
            "model": "onerec_sft", "split": "beauty", "seed": 42,
            "metrics": {"Recall@10": 0.09},
            "config": {"evaluation_protocol": "leave_one_out"},
            "extra": {"evaluation_level": "item"},
        },
        {
            "model": "onerec_sft", "split": "beauty", "seed": 42,
            "metrics": {"Recall@10": 0.06},
            "config": {"evaluation_protocol": "global_temporal"},
            "extra": {"evaluation_level": "item"},
        },
        {
            "model": "onerec_sft", "split": "beauty", "seed": 42,
            "metrics": {"Recall@10": 0.12},
            "config": {"evaluation_protocol": "leave_one_out"},
            "extra": {"evaluation_level": "sid"},
        },
    ]

    groups = group(records)
    assert len(groups) == 3
    table = render_md(groups, ["Recall@10"])
    assert "protocol" in table
    assert "level" in table
    assert "global_temporal" in table


@pytest.mark.parametrize("model", ["sasrec", "hstu", "tiger"])
def test_training_variants_are_reported_separately(model):
    from scripts.aggregate_results import render_csv

    original = {"eval_every_steps": 20} if model == "tiger" else {}
    updated = ({"step_schedule": "optimizer_step"} if model == "tiger"
               else {"sequence_supervision": "real_pairs_v1"})
    records = [{"model": model, "split": "test", "seed": i, "config": config, "metrics": {}}
               for i, config in enumerate([original, {**original, **updated}])]
    groups = group(records)
    assert len(groups) == 2
    assert next(iter(updated.values())) in render_md(groups, [])
    assert next(iter(updated.values())) in render_csv(groups, [])


@pytest.mark.parametrize("model,configs", [
    ("sasrec", [{"loss_type": "ce"}, {"loss_type": "bce"}]),
    ("hstu", [{"loss_type": "ce"}, {"loss_type": "sampled_softmax"}]),
    ("rankmixer", [{}, {"training_order": "streaming_parquet"}]),
])
def test_objectives_and_input_order_are_not_averaged_together(model, configs):
    records = [{"model": model, "config": config} for config in configs]
    assert len(group(records)) == 2
