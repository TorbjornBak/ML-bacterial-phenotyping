import time
from types import SimpleNamespace

import pytest

from utilities.resource_monitoring import (
    RESOURCE_FIELDS,
    ResourceMonitor,
    _descendant_rss_bytes,
    ingest_slurm_record,
    parse_slurm_elapsed,
    parse_slurm_max_rss,
    measure_stage,
)


def test_process_tree_sample_keeps_live_rss_when_a_worker_exits(monkeypatch):
    psutil = pytest.importorskip("psutil")

    def exited():
        raise psutil.ZombieProcess(20619)

    parent = SimpleNamespace(
        memory_info=lambda: SimpleNamespace(rss=100),
        children=lambda recursive: [
            SimpleNamespace(memory_info=exited),
            SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=40)),
        ],
    )
    monkeypatch.setattr(psutil, "Process", lambda pid: parent)

    assert _descendant_rss_bytes(1) == 140


def test_stage_measurement_has_consistent_cpu_and_memory_schema():
    with measure_stage("counting", condition_id="full-k8") as stage:
        time.sleep(0.002)

    record = stage.record
    assert set(RESOURCE_FIELDS).issubset(record)
    assert record["stage"] == "counting"
    assert record["condition_id"] == "full-k8"
    assert record["wall_time_seconds"] >= 0
    assert record["cpu_time_seconds"] >= 0
    assert record["peak_rss_bytes"] > 0
    assert record["gpu_peak_allocated_bytes"] is None
    assert record["gpu_peak_reserved_bytes"] is None


def test_resource_monitor_can_record_multiple_stages_and_export_records():
    monitor = ResourceMonitor(condition_id="pilot")
    with monitor.stage("loading"):
        pass
    with monitor.stage("fitting"):
        pass
    assert [row["stage"] for row in monitor.records] == ["loading", "fitting"]
    assert all(row["condition_id"] == "pilot" for row in monitor.records)


def test_slurm_ingestion_normalizes_elapsed_and_maxrss():
    row = ingest_slurm_record("00:01:02", "1.5G", job_id="123")
    assert row["slurm_job_id"] == "123"
    assert row["slurm_elapsed_seconds"] == 62
    assert row["slurm_max_rss_bytes"] == int(1.5 * 1024**3)


def test_slurm_parsers_accept_binary_units_and_missing_accounting_values():
    assert parse_slurm_max_rss("1.5GiB") == int(1.5 * 1024**3)
    assert parse_slurm_max_rss("N/A") is None
    assert parse_slurm_elapsed("1-02:03:04.5") == 93784.5
    assert parse_slurm_elapsed("Unknown") is None


def test_resource_monitor_records_failed_stages_before_propagating_error():
    monitor = ResourceMonitor(condition_id="failed")
    with pytest.raises(RuntimeError, match="boom"):
        with monitor.stage("fitting"):
            raise RuntimeError("boom")
    assert len(monitor.records) == 1
    assert monitor.records[0]["stage"] == "fitting"


def test_stage_peak_rss_excludes_the_process_lifetime_high_water_mark(monkeypatch):
    """ru_maxrss never falls, so it must not leak into the per-stage peak."""

    pytest.importorskip("psutil")
    import utilities.resource_monitoring as monitoring

    live = iter([100, 120, 110, 105, 105, 105, 105, 105])
    monkeypatch.setattr(monitoring, "_live_rss_bytes", lambda pid: next(live, 105))
    monkeypatch.setattr(monitoring, "_self_rss_bytes", lambda: 10_000)
    with measure_stage("fitting", sample_interval_seconds=0.001) as stage:
        time.sleep(0.02)

    record = stage.record
    assert record["start_rss_bytes"] == 100
    assert 105 <= record["stage_peak_rss_bytes"] <= 120
    assert record["peak_rss_bytes"] == 10_000


def test_stage_peak_rss_is_none_without_live_sampling(monkeypatch):
    import utilities.resource_monitoring as monitoring

    monkeypatch.setattr(monitoring, "_live_rss_bytes", lambda pid: None)
    with measure_stage("fitting") as stage:
        pass
    assert stage.record["start_rss_bytes"] is None
    assert stage.record["stage_peak_rss_bytes"] is None
    assert stage.record["peak_rss_bytes"] > 0
