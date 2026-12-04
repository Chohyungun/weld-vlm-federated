"""CPU-only synthetic fault worker. Never operates on the live run."""

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import torch
from fl import followup

torch.set_num_threads(1)


def sandbox_root():
    value = os.environ.get("WELD_FAULT_TEST_ROOT")
    if not value:
        raise ValueError("Fault tests require an explicit sandbox")
    root = Path(value).resolve()
    if (root / ".synthetic-recovery-test").read_text() != "synthetic-only":
        raise ValueError("Missing synthetic test marker")
    if root.is_relative_to(ROOT / "outputs"):
        raise ValueError("Fault tests cannot use training outputs")
    return root


class SyntheticBackend:
    def __init__(self, *, fail_loss=False, fail_optimizer=False):
        self.model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.3))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.seen = []
        self.fail_loss = fail_loss
        if fail_optimizer:
            original = self.optimizer.step
            count = [0]

            def step(*args, **kwargs):
                result = original(*args, **kwargs)
                count[0] += 1
                if count[0] == 4:
                    raise torch.OutOfMemoryError(
                        "Injected after optimizer mutation; no GPU allocation"
                    )
                return result

            self.optimizer.step = step

    def adapter(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def inject(self, state):
        self.model.load_state_dict(state, strict=True)

    def loss(self, row):
        self.seen.append(row["image_id"])
        if self.fail_loss and len(self.seen) == 14:
            raise torch.OutOfMemoryError("Injected loss allocation failure; no GPU allocation")
        x = torch.tensor([[row["x"], random.random() + float(np.random.random())]])
        loss = torch.nn.functional.cross_entropy(
            self.model(x), torch.tensor([row["y"]]), reduction="sum"
        )
        return loss, 1, row["tokens"]


def fixture():
    torch.manual_seed(777)
    initial = SyntheticBackend().adapter()
    rows = [
        {"image_id": f"synthetic:{i}", "split": "train", "x": i / 10, "y": i % 2, "tokens": i + 1}
        for i in range(13)
    ]
    cfg = {
        "seed": 17,
        "local_epochs": 2,
        "rounds": 10,
        "grad_accum": 3,
        "learning_rate": 0.01,
        "lrf": 0.01,
        "checkpoint_every": 3,
        "expected_tokens": {"C1": 91},
        "loss_normalization": "image_task_weighted",
    }
    return initial, rows, cfg


def train(folder, backend=None, **kwargs):
    folder = Path(folder).resolve()
    allowed = sandbox_root()
    if not folder.is_relative_to(allowed.resolve()):
        raise ValueError("Synthetic checkpoint destination outside marked test sandbox")
    initial, rows, cfg = fixture()
    backend = backend or SyntheticBackend()
    return followup.train_client(
        backend,
        rows,
        initial,
        cfg,
        protocol_sha="synthetic-recovery-v1",
        round_index=2,
        client="C1",
        path=folder / "C1.pt",
        repo=ROOT,
        **kwargs,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=["kill_after_update", "kill_during_write", "oom_loss", "oom_optimizer", "lock"],
    )
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if not args.folder.resolve().is_relative_to(sandbox_root()):
        raise ValueError("Refusing non-synthetic directory")
    if args.mode == "lock":
        with followup.run_lock(args.folder, repo=ROOT):
            print(json.dumps({"locked": True, "pid": os.getpid()}), flush=True)
            while True:
                time.sleep(0.1)
    if args.mode == "kill_during_write":
        original = torch.save

        def interrupted_save(value, stream, *a, **kw):
            if value.get("steps") == 6:
                stream.write(b"interrupted checkpoint bytes")
                stream.flush()
                os.fsync(stream.fileno())
                os._exit(88)
            return original(value, stream, *a, **kw)

        torch.save = interrupted_save

    def after_update(step):
        if args.mode == "kill_after_update" and step == 4:
            os._exit(87)

    train(
        args.folder,
        SyntheticBackend(
            fail_loss=args.mode == "oom_loss", fail_optimizer=args.mode == "oom_optimizer"
        ),
        after_update=after_update,
    )


if __name__ == "__main__":
    main()
