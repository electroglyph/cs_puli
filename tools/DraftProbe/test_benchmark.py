"""Offline checks using the same measurements as the README."""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import benchmark
import report


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.runs = {}
        environments = json.loads((report.LOGS / "dflash-environments.json").read_text())
        blocks = (report.LOGS / "draft-verification-linux-x64.txt").read_text().split("\n\n")
        for tag in ("cuda0", "vulkan0"):
            directory = self.root / tag
            directory.mkdir()
            self.runs[tag] = directory
            (directory / "environment.json").write_text(json.dumps(environments[tag]))
            for mode in ("suite", "parallel"):
                shutil.copy(report.LOGS / f"dflash-{mode}-{tag}.jsonl", directory)
            gpu, backend = report.DEVICES[tag]
            for kind in benchmark.PROMPTS:
                title = f"{gpu} / {backend.lower()} / {kind}\n"
                block = next(b for b in blocks if b.startswith(title))
                (directory / f"{kind}.log").write_text(block[len(title):])

    def test_compare_and_regenerate(self):
        out = self.root / "comparison"
        with contextlib.redirect_stdout(io.StringIO()):
            benchmark.summarize(list(self.runs.values()), out)
            single = self.runs["cuda0"]
            benchmark.summarize([single], single)
            first = (single / "README.md").read_bytes()
            benchmark.summarize([single], single)
        self.assertEqual(first, (single / "README.md").read_bytes())
        doc = (out / "README.md").read_text(encoding="utf-8")
        self.assertIn("RTX 3090 Ti", doc)
        self.assertIn("A770", doc)
        self.assertNotIn("| replace |", doc)
        self.assertEqual(len((out / "parallel.csv").read_text().splitlines()), 11)

    def test_compare_native_and_worker_on_one_device(self):
        native = self.runs["cuda0"]
        worker = self.root / "worker"
        shutil.copytree(native, worker)
        for directory, path in [(native, "native"), (worker, "worker")]:
            meta = directory / "environment.json"
            meta.write_text(json.dumps({**json.loads(meta.read_text()), "draft_path": path}))
        out = self.root / "cuda-comparison"
        with contextlib.redirect_stdout(io.StringIO()):
            benchmark.summarize([native, worker], out)
        for name in ("suite.csv", "parallel.csv", "prefill.csv", "README.md"):
            self.assertIn("(worker)", (out / name).read_text(encoding="utf-8"))
        with self.assertRaisesRegex(SystemExit, "Duplicate"):
            benchmark.summarize([native, native], self.root / "duplicate")

    def test_cuda_path_change(self):
        run = self.runs["cuda0"]
        (run / "suite.log").write_text("CUDA 0: Test GPU\nNative CUDA DFlash-2 INT4 G64, matrix tile 16\n")
        meta = {}
        benchmark.save_metadata(run, meta)
        self.assertEqual(meta, {"gpu": "Test GPU", "draft_path": "native"})
        (run / "parallel.log").write_text("Cuda device 0\n")
        with self.assertRaisesRegex(SystemExit, "Draft path changed"):
            benchmark.check_path(run, meta, "parallel")

    def test_mixed_checkpoints(self):
        path = self.runs["cuda0"] / "dflash-parallel-cuda0.jsonl"
        path.write_text(path.read_text().replace(benchmark.WEIGHTS, "other", 1))
        with self.assertRaisesRegex(SystemExit, "checkpoint"):
            benchmark.read_results(self.runs["cuda0"])

    def test_incomplete_prefill(self):
        log = self.runs["cuda0"] / "long.log"
        log.write_text("\n".join(line for line in log.read_text().splitlines() if not line.startswith("3,")))
        with self.assertRaisesRegex(SystemExit, "three single-request runs"):
            benchmark.read_results(self.runs["cuda0"])


if __name__ == "__main__":
    unittest.main()
