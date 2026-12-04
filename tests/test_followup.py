"""Fault/restart tests for the follow-up; no GPU, network, or study data."""

import copy
import random

import numpy as np
import pytest
import torch

from fl.followup import (
    adapter_digest,
    aggregate_clients,
    atomic_write,
    read_checkpoint,
    run_lock,
    save_checkpoint,
    train_client,
)
from vlm.followup_runtime import select_validation, validation_scores


class TinyBackend:
    def __init__(self):
        self.model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.2))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.seen = []

    def adapter(self):
        return {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def inject(self, state):
        self.model.load_state_dict(state, strict=True)

    def loss(self, row):
        self.seen.append(row["image_id"])
        x = torch.tensor([[row["x"], random.random() + float(np.random.random())]])
        y = torch.tensor([row["y"]])
        n = row["tokens"]
        return torch.nn.functional.cross_entropy(self.model(x), y, reduction="sum") * n, n


@pytest.fixture
def fixture():
    torch.manual_seed(123)
    initial = TinyBackend().adapter()
    rows = [
        {"image_id": str(i), "split": "train", "x": i / 10, "y": i % 2, "tokens": i + 1}
        for i in range(10)
    ]
    cfg = {
        "seed": 17,
        "local_epochs": 2,
        "rounds": 10,
        "grad_accum": 3,
        "learning_rate": 0.01,
        "lrf": 0.01,
        "checkpoint_every": 1,
        "expected_tokens": {"C1": 55},
    }
    return initial, rows, cfg


def train(tmp_path, fixture, name, backend=None, **kwargs):
    initial, rows, cfg = fixture
    return train_client(
        backend or TinyBackend(),
        rows,
        initial,
        cfg,
        protocol_sha="fixed",
        round_index=3,
        client="C1",
        path=tmp_path / f"{name}.pt",
        repo=tmp_path,
        **kwargs,
    )


@pytest.mark.parametrize("interrupt_after", [1, 3, 4, 7, 8])
def test_restart_matches_uninterrupted_with_rng_and_partial_batches(
    tmp_path, fixture, interrupt_after
):
    reference = train(tmp_path, fixture, "reference")

    def crash(step):
        if step == interrupt_after:
            raise RuntimeError("power failure")

    with pytest.raises(RuntimeError, match="power failure"):
        train(tmp_path, fixture, "resumed", after_update=crash)
    result = train(tmp_path, fixture, "resumed")
    assert result["adapter_sha"] == reference["adapter_sha"]
    assert result["steps"] == 8
    assert result["cursor"] == 20
    assert result["supervised_tokens"] == 110
    assert result["loss_sum"] == reference["loss_sum"]


def test_completed_client_is_not_trained_again(tmp_path, fixture):
    expected = train(tmp_path, fixture, "client")
    backend = TinyBackend()
    actual = train(tmp_path, fixture, "client", backend)
    assert not backend.seen
    assert actual["adapter_sha"] == expected["adapter_sha"]


def test_image_normalized_loss_keeps_actual_token_count_across_restart(tmp_path, fixture):
    class ImageBackend(TinyBackend):
        def loss(self, row):
            ce, n = super().loss(row)
            return ce / n, 1, n

    initial, rows, cfg = fixture
    cfg = cfg | {"loss_normalization": "image_task_weighted"}
    fixture = (initial, rows, cfg)
    reference = train(tmp_path, fixture, "image_ref", ImageBackend())

    def crash(step):
        if step == 3:
            raise RuntimeError("crash")

    with pytest.raises(RuntimeError):
        train(tmp_path, fixture, "image_resume", ImageBackend(), after_update=crash)
    resumed = train(tmp_path, fixture, "image_resume", ImageBackend())
    assert reference["adapter_sha"] == resumed["adapter_sha"]
    assert resumed["supervised_tokens"] == 110 and resumed["loss_normalization_mass"] == 20


@pytest.mark.parametrize("change", ["rows", "start", "protocol"])
def test_resume_rejects_changed_identity(tmp_path, fixture, change):
    train(tmp_path, fixture, "client")
    initial, rows, cfg = copy.deepcopy(fixture)
    if change == "rows":
        rows[0]["x"] = 999
    elif change == "start":
        next(iter(initial.values())).add_(1)
    else:
        cfg["seed"] += 1
    with pytest.raises(ValueError, match="identity"):
        train(tmp_path, (initial, rows, cfg), "client")


def test_stop_saves_boundary_then_resumes(tmp_path, fixture):
    backend = TinyBackend()
    with pytest.raises(InterruptedError):
        train(tmp_path, fixture, "stopped", backend, stop_requested=lambda: len(backend.seen) >= 3)
    saved = read_checkpoint(tmp_path / "stopped.pt")
    assert saved["cursor"] == 3 and saved["status"] == "paused"
    assert (
        train(tmp_path, fixture, "stopped")["adapter_sha"]
        == train(tmp_path, fixture, "reference")["adapter_sha"]
    )


def test_failed_atomic_write_keeps_previous_checkpoint(tmp_path):
    path = tmp_path / "state.pt"
    save_checkpoint(path, {"good": 1}, repo=tmp_path)

    def broken(f):
        f.write(b"broken")
        raise OSError("disk interrupted")

    with pytest.raises(OSError):
        atomic_write(path, broken, repo=tmp_path)
    assert read_checkpoint(path) == {"good": 1}


@pytest.mark.parametrize("name", ["CTO_GATE_OPEN", "MERGE_HEAD"])
def test_write_gate(tmp_path, name):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / name).touch()
    with pytest.raises(RuntimeError):
        save_checkpoint(tmp_path / "state.pt", {"x": 1}, repo=tmp_path)
    assert not (tmp_path / "state.pt").exists()


def test_exclusive_lock(tmp_path):
    with run_lock(tmp_path, repo=tmp_path):
        with pytest.raises(OSError):
            with run_lock(tmp_path, repo=tmp_path):
                pass


def test_two_round_downlink_aggregation_and_missing_client_refusal(tmp_path, fixture):
    initial, rows, cfg = fixture
    cfg = cfg | {"local_epochs": 1, "expected_tokens": {}}
    parents = []
    for round_index in range(2):
        results = {}
        for client in ("C1", "C2", "C3"):
            results[client] = train_client(
                TinyBackend(),
                rows,
                initial,
                cfg,
                protocol_sha="fixed",
                round_index=round_index,
                client=client,
                path=tmp_path / f"{round_index}_{client}.pt",
                repo=tmp_path,
            )
        with pytest.raises(ValueError, match="Missing"):
            aggregate_clients(
                {"C1": results["C1"]},
                initial,
                clients=["C1", "C2", "C3"],
                protocol_sha="fixed",
                round_index=round_index,
            )
        result = aggregate_clients(
            results,
            initial,
            clients=["C1", "C2", "C3"],
            protocol_sha="fixed",
            round_index=round_index,
        )
        parents.append(result["parent_sha"])
        assert all(
            r["identity"]["start_adapter_sha"] == adapter_digest(initial) for r in results.values()
        )
        for k in initial:
            torch.testing.assert_close(
                result["adapter"][k], sum(r["adapter"][k] for r in results.values()) / 3
            )
        altered = copy.deepcopy(results)
        altered["C2"]["identity"]["start_adapter_sha"] = "wrong"
        with pytest.raises(ValueError, match="different global"):
            aggregate_clients(
                altered,
                initial,
                clients=["C1", "C2", "C3"],
                protocol_sha="fixed",
                round_index=round_index,
            )
        initial = result["adapter"]
    assert parents[0] != parents[1]


def test_token_weighted_not_image_weighted_aggregation(tmp_path, fixture):
    initial, rows, cfg = fixture
    results = {}
    for client, scale in [("C1", 1), ("C2", 3)]:
        changed = [{**r, "tokens": r["tokens"] * scale} for r in rows]
        results[client] = train_client(
            TinyBackend(),
            changed,
            initial,
            cfg | {"expected_tokens": {}},
            protocol_sha="fixed",
            round_index=0,
            client=client,
            path=tmp_path / f"{client}.pt",
            repo=tmp_path,
        )
    combined = aggregate_clients(
        results, initial, clients=["C1", "C2"], protocol_sha="fixed", round_index=0
    )
    assert combined["weights"] == {"C1": 110, "C2": 330}
    for key in initial:
        torch.testing.assert_close(
            combined["adapter"][key],
            results["C1"]["adapter"][key] * 0.25 + results["C2"]["adapter"][key] * 0.75,
        )


def test_validation_sampling_and_failure_in_denominator():
    rows = [
        {
            "image_id": "defect",
            "client": "C1",
            "split": "val",
            "skeleton": {"defects": [{"type": "100", "bbox_px": [0, 0, 10, 10]}]},
        },
        {"image_id": "normal", "client": "C1", "split": "val", "skeleton": {"defects": []}},
    ]
    selected = select_validation(rows, 16)
    assert select_validation(list(reversed(rows)), 16) == selected
    generations = [
        {"image_id": "defect", "text": "no json", "stop": "length_or_other"},
        {
            "image_id": "normal",
            "text": '{"defects":[{"iso_code":"100","bbox_2d":[0,0,10,10]}]}',
            "stop": "eos",
        },
    ]
    scores = validation_scores(rows, generations, selected, ["100"])
    counts = scores["unweighted_sample"]["per_class_counts"]["100"]
    assert counts["fn"] == 1 and counts["fp"] == 1 and counts["tp"] == 0
    assert scores["unweighted_sample"]["macro_f1"] == 0
    assert len(scores["parse_failures"]) == 1
    with pytest.raises(ValueError, match="test rows"):
        select_validation([{**rows[0], "split": "test"}], 16)


def test_frozen_subset_order_is_restored(tmp_path):
    import json
    from fl.followup import file_sha
    from scripts.followup_federated import groups_for

    path = tmp_path / "pairs.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({"image_id": str(i), "client": "C1", "split": "train"}) for i in range(4)
        )
    )
    protocol = {
        "config": {"pairs_path": str(path)},
        "pairs_sha256": file_sha(path),
        "train_ids": {"C1": ["3", "1"]},
    }
    groups, val = groups_for(protocol)
    assert [r["image_id"] for r in groups["C1"]] == ["3", "1"]
    assert val == []


def test_completed_checkpoint_must_have_expected_steps(tmp_path, fixture):
    train(tmp_path, fixture, "client")
    path = tmp_path / "client.pt"
    saved = read_checkpoint(path)
    saved["steps"] += 1
    save_checkpoint(path, saved, repo=tmp_path)
    with pytest.raises(ValueError, match="accounting"):
        train(tmp_path, fixture, "client")


def test_validation_cache_rejects_corruption_and_wrong_binding(tmp_path):
    from fl.followup import digest_json, save_json
    from vlm.followup_runtime import read_validation_cache

    binding = {"protocol_sha": "a", "round": 1, "adapter_sha": "b", "selection_sha": "c"}
    generation = {"binding": binding, "generation": {"image_id": "one", "text": '{"defects":[]}'}}
    save_json(tmp_path / "generation_0000.json", generation, repo=tmp_path)
    result = {"binding": binding, "generation_sha256": digest_json([generation]), "n_images": 1}
    result["score_sha256"] = digest_json(result)
    save_json(tmp_path / "score.json", result, repo=tmp_path)
    assert read_validation_cache(tmp_path, binding, {"one"}) == result
    with pytest.raises(ValueError, match="identity"):
        read_validation_cache(tmp_path, binding | {"adapter_sha": "wrong"}, {"one"})
    generation["generation"]["text"] = "changed"
    save_json(tmp_path / "generation_0000.json", generation, repo=tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        read_validation_cache(tmp_path, binding, {"one"})


def test_controller_resumes_between_clients_without_retraining(tmp_path, fixture, monkeypatch):
    import subprocess
    from collections import Counter
    from scripts import followup_federated as runner
    from vlm.followup_runtime import validate_round

    initial, rows, cfg = fixture
    cfg = cfg | {"rounds": 2, "local_epochs": 1, "expected_tokens": {}, "classes": ["100"]}
    groups = {c: [{**r, "client": c} for r in rows] for c in ["C1", "C2", "C3"]}
    val = [{"split": "val", "client": "C1", "image_id": "v1", "skeleton": {"defects": []}}]
    selected = select_validation(val, 16)
    protocol = {"config": cfg, "sha256": "fixed", "validation_selection": selected}
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "load_protocol", lambda *a, **k: protocol)
    monkeypatch.setattr(runner, "groups_for", lambda p: (groups, val))
    run = tmp_path / "run"
    calls = Counter()
    fail = {"once": True}

    class GeneratingTiny(TinyBackend):
        def generate(self, row):
            return {"image_id": row["image_id"], "text": '{"defects":[]}', "stop": "eos"}

    def fake_worker(cmd, cwd):
        action = cmd[cmd.index("--action") + 1]
        number = int(cmd[cmd.index("--round") + 1])
        client = cmd[cmd.index("--client") + 1]
        calls[action, number, client] += 1
        if action == "initial":
            save_checkpoint(
                runner.global_path(run, 0),
                {
                    "protocol_sha": "fixed",
                    "round": 0,
                    "parent_sha": None,
                    "adapter": initial,
                    "adapter_sha": adapter_digest(initial),
                },
                repo=tmp_path,
            )
        elif action == "client":
            previous = runner.read_global(run, protocol, number - 1)
            train_client(
                TinyBackend(),
                groups[client],
                previous["adapter"],
                cfg,
                protocol_sha="fixed",
                round_index=number - 1,
                client=client,
                path=run / f"round_{number:02d}" / f"{client}.pt",
                repo=tmp_path,
            )
            if client == "C2" and fail["once"]:
                fail["once"] = False
                raise RuntimeError("controller lost after client commit")
        else:
            validate_round(
                GeneratingTiny(),
                val,
                selected,
                runner.read_global(run, protocol, number),
                protocol,
                folder=run / "validation" / f"round_{number:02d}",
                repo=tmp_path,
            )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(runner.subprocess, "run", fake_worker)
    with pytest.raises(RuntimeError, match="controller lost"):
        runner.run_experiment(run)
    runner.run_experiment(run)
    for number in [1, 2]:
        for client in ["C1", "C2", "C3"]:
            assert calls["client", number, client] == 1
    before = calls.copy()
    runner.run_experiment(run)
    assert calls == before
    last = runner.read_global(run, protocol, 2)
    assert last["parent_sha"] == runner.read_global(run, protocol, 1)["adapter_sha"]
