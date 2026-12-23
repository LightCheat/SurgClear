"""All writes, including the fake forbidden area, stay under this run's tmp."""
import ast
import builtins
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from phase127.v1 import contracts, offline, queue_sim

FIRST = "20261221T000000Z-00000001"
SECOND = "20261221T000000Z-00000002"
DAG = [{"id": "a", "input": "alpha", "config": {"scale": 2}},
       {"id": "b", "input": "beta"}, {"id": "c", "deps": ["a", "b"]}]


def snapshot(path):
    """Check content and identity without treating verification reads as writes."""
    s = path.lstat()
    return (s.st_dev, s.st_ino, s.st_mode, s.st_size, s.st_mtime_ns, s.st_ctime_ns,
            s.st_uid, s.st_gid, s.st_nlink, path.read_bytes())


@contextmanager
def no_opens():
    """No data may be opened by any of the usual Python file APIs."""
    with patch.object(builtins, "open", side_effect=AssertionError) as plain, \
            patch.object(io, "open", side_effect=AssertionError) as stream, \
            patch.object(os, "open", side_effect=AssertionError) as raw:
        yield
        for intercepted in (plain, stream, raw):
            intercepted.assert_not_called()


class PrivateRun(unittest.TestCase):
    def setUp(self):
        # Fail closed even if tempfile would otherwise fall back to a system directory.
        tmp = Path(os.environ["TMPDIR"])
        parts = tmp.relative_to(contracts.BASE).parts
        if len(parts) < 2 or parts[1] != "tmp" or ".." in parts:
            raise ValueError("TMPDIR must be inside a verified run's tmp")
        contracts.run_path(parts[0])
        contracts.directories(tmp)
        private = tempfile.TemporaryDirectory(dir=tmp, prefix="test-")
        self.addCleanup(private.cleanup)
        sandbox = Path(private.name)
        self.fake = sandbox / "forbidden"
        self.fake.mkdir()
        self.sentinels = {}
        for name in ("sentinel", "fixture.csv", "fake.lock"):
            p = self.fake / name
            p.write_bytes(b"synthetic-only")
            self.sentinels[p] = snapshot(p)
        self.addCleanup(self.check_sentinels)
        base = sandbox / "runs"
        base.mkdir()
        replacement = patch.object(contracts, "BASE", base)
        replacement.start()
        self.addCleanup(replacement.stop)
        self.run_dir = contracts.run_path(FIRST, create=True)
        self.root = self.queue_dir(self.run_dir)

    def check_sentinels(self):
        self.assertEqual(set(self.fake.iterdir()), set(self.sentinels))
        for path, before in self.sentinels.items():
            self.assertEqual(snapshot(path), before, path.name)

    @staticmethod
    def queue_dir(run_dir, name="probe"):
        root = run_dir / "tmp" / name
        root.mkdir(parents=True)
        return root


class QueueTests(PrivateRun):
    def test_two_competitors_and_release(self):
        evidence = queue_sim.lock_probe(self.root)
        self.assertIs(evidence["blocked"], True)
        self.assertIs(evidence["reacquired"], True)
        self.assertNotEqual(evidence["parent_pid"], evidence["child_pid"])
        self.assertEqual(evidence["child_exit"], 0)

    def test_duplicate_unknown_and_cyclic_dependencies(self):
        for jobs in ([{"id": "a"}, {"id": "a"}], [{"id": "x", "deps": ["y"]}],
                     [{"id": "a", "deps": ["b"]}, {"id": "b", "deps": ["a"]}]):
            with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                queue_sim.run_demo(self.root, jobs)

    def test_dependency_failure_blocks_work(self):
        outcome = queue_sim.run_demo(self.root, DAG, {"id": "a", "when": "fail"})
        self.assertEqual(outcome["status"]["a"], "failed")
        self.assertEqual(outcome["status"]["c"], "blocked")
        self.assertNotIn("c", outcome["results"])
        self.assertGreater(outcome["attempts"]["a"], 1)

    def test_fault_boundaries_and_recovery(self):
        baseline = queue_sim.run_demo(self.root, DAG)["results"]
        for fault in ("before", "during", "after"):
            with self.subTest(fault=fault):
                root = self.queue_dir(self.run_dir, fault)
                first = queue_sim.run_demo(root, DAG, dict(id="a", when=fault))
                self.assertEqual(first["status"]["a"], "interrupted")
                self.assertNotIn("c", first["results"])
                resumed = queue_sim.run_demo(root, DAG)
                self.assertEqual(resumed["results"], baseline)
                self.assertEqual("a" in resumed["hits"], fault == "after")
                self.assertEqual(resumed["attempts"]["a"], 1 if fault == "after" else 2)

    def test_idempotence_and_independent_runs(self):
        first = queue_sim.run_demo(self.root, DAG)
        self.assertEqual(first["schema_version"], contracts.SCHEMA_VERSION)
        self.assertEqual(first["status"], dict(a="success", b="success", c="success"))
        json.dumps(first, allow_nan=False)
        original = {Path(p): snapshot(Path(p)) for p in first["paths"].values()}
        again = queue_sim.run_demo(self.root, DAG)
        self.assertEqual(again["attempts"], first["attempts"])
        self.assertEqual(again["results"], first["results"])
        self.assertCountEqual(again["hits"], ["a", "b", "c"])
        second = self.queue_dir(contracts.run_path(SECOND, create=True))
        fresh = queue_sim.run_demo(second, DAG)
        self.assertFalse(fresh["hits"])
        self.assertEqual(fresh["results"], first["results"])
        reordered = queue_sim.run_demo(self.queue_dir(self.run_dir, "reordered"),
                                       [DAG[1], DAG[0], DAG[2]])
        self.assertNotEqual(first["order"], reordered["order"])
        self.assertEqual(reordered["results"], first["results"])
        self.assertEqual({p: snapshot(p) for p in original}, original)

    def test_invalid_cache_never_reused(self):
        for name, bad in (("truncated", b'{"x":'), ("edited", b'{"value":"altered"}'),
                          ("wrong_number", b"-123")):
            with self.subTest(name=name):
                root = self.queue_dir(self.run_dir, name)
                result = queue_sim.run_demo(root, DAG)
                file = Path(result["paths"]["a"])
                self.assertTrue(file.is_relative_to(root))
                contracts.directories(file.parent)
                self.assertEqual(contracts.safe_path(file.parent, file.name), file)
                file.write_bytes(bad)
                check = queue_sim.run_demo(root, DAG)
                self.assertNotIn("a", check["hits"])
                self.assertTrue(check["issues"])
                if check["status"]["a"] == "failed":
                    self.assertEqual(check["status"]["c"], "blocked")
                    self.assertEqual(file.read_bytes(), bad)
                else:
                    self.assertEqual(check["results"], result["results"])

    def test_cache_tracks_configuration_data_and_dependencies(self):
        queue_sim.run_demo(self.root, DAG)
        modified = dict(DAG[0], config={"scale": 3})
        for update in (modified, dict(modified, input="gamma")):
            with self.subTest(job=update):
                result = queue_sim.run_demo(self.root, [update, *DAG[1:]])
                self.assertEqual(result["status"]["c"], "success")
                self.assertCountEqual(result["hits"], ["b"])


class IsolationTests(PrivateRun):
    def test_input_manifest_detects_edit_or_unsafe_file(self):
        inputs = self.run_dir / "inputs"
        inputs.mkdir()
        files = []
        for name in contracts.NAMES:
            data = (name + " synthetic").encode("ascii")
            contracts.write_new(inputs, name, data)
            files.append(offline.describe(name, data))
        manifest = dict(schema_version=contracts.SCHEMA_VERSION, run_id=FIRST,
                        files=files, errors=[])
        contracts.write_new(self.run_dir, "manifest.json", json.dumps(manifest))
        self.assertEqual(set(offline.copies(self.run_dir)), set(contracts.NAMES))
        target = inputs / contracts.NAMES[0]
        target.write_bytes(b"edit")
        with self.assertRaises(ValueError):
            offline.copies(self.run_dir)
        target.unlink()
        target.symlink_to(self.fake / "fixture.csv")
        with self.assertRaises(ValueError):
            offline.copies(self.run_dir)

    def test_traversal_absolute_names_and_outside_root(self):
        with no_opens():
            for name in ("..", "../forbidden", "sub/file", str(self.fake / "fixture.csv")):
                with self.subTest(name=name):
                    with self.assertRaises(ValueError):
                        contracts.write_new(self.root, name, "unexpected")
                    with self.assertRaises(ValueError):
                        contracts.run_path(name, create=True)
            for root in (self.fake, self.root / ".." / "probe", self.run_dir):
                with self.subTest(root=root), self.assertRaises(ValueError):
                    queue_sim.run_demo(root, DAG)

    def test_reject_symlink_file_directory_and_queue_ancestor(self):
        alias = self.root / "link"
        alias.symlink_to(self.fake / "fixture.csv")
        escaped = self.root / "alias"
        escaped.symlink_to(self.fake, target_is_directory=True)
        with no_opens():
            with self.assertRaises(ValueError):
                contracts.read_bytes(alias)
            with self.assertRaises(ValueError):
                contracts.write_new(self.root, "link", "unexpected")
            with self.assertRaises(ValueError):
                contracts.read_bytes(escaped / "fixture.csv")
            with self.assertRaises(ValueError):
                queue_sim.run_demo(escaped, DAG)

    def test_reject_symlink_mock_lock_before_fork(self):
        (self.root / "mock_gpu.lock").symlink_to(self.fake / "fake.lock")
        with no_opens(), patch.object(os, "fork", side_effect=AssertionError) as fork:
            with self.assertRaises(ValueError):
                queue_sim.lock_probe(self.root)
            with self.assertRaises(ValueError):
                queue_sim.run_demo(self.root, DAG)
            fork.assert_not_called()

    def test_no_existing_result_or_run_overwrite(self):
        file = contracts.write_new(self.root, "old", "preserve")
        before = snapshot(file)
        with self.assertRaises(FileExistsError):
            contracts.write_new(self.root, "old", "unexpected")
        with self.assertRaises(FileExistsError):
            contracts.run_path(FIRST, create=True)
        second = contracts.run_path(SECOND, create=True)
        contracts.write_new(second, "old", "different")
        self.assertEqual(snapshot(file), before)

    def test_publication_preserves_first_output_on_rerun(self):
        for number in [1, 2]:
            destination, first = offline.output(self.run_dir, "synthetic", "demos")
            self.assertEqual(first, number == 1)
            offline.publish(self.run_dir, destination, {"synthetic.json": str(number)}, first)
            self.assertEqual(contracts.read_bytes(destination / "synthetic.json"),
                             str(number).encode("ascii"))
            self.assertEqual(contracts.read_bytes(self.run_dir / "synthetic.json"), b"1")

    def test_bad_job_ids_shell_and_module_requests_rejected(self):
        bad = [{"id": key} for key in ("", "..", "../x", "a/b", str(self.fake))]
        bad.extend([{"id": "a", "command": "inert"}, {"id": "a", "module": "inert"},
                    {"id": "a", "kind": "shell"}])
        with patch.object(os, "system", side_effect=AssertionError), \
                patch.object(os, "popen", side_effect=AssertionError):
            for job in bad:
                with self.subTest(job=job), self.assertRaises(ValueError):
                    queue_sim.run_demo(self.root, [job])


class StaticBoundary(unittest.TestCase):
    def test_only_local_and_stdlib_imports_no_dynamic_or_shell_invocation(self):
        # Inspect new executable modules only. No source or module from prior phases is opened.
        package = Path(contracts.__file__).absolute().parent
        contracts.directories(package)
        files = list(package.glob("*.py"))
        self.assertTrue(files)
        for file in files:
            tree = ast.parse(contracts.read_bytes(file), filename=file.name)
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [n.name for n in node.names]
                elif isinstance(node, ast.ImportFrom):
                    self.assertLessEqual(node.level, 1, file.name)
                    if node.level == 0:
                        names = [node.module]
                for name in names:
                    top = name.split(".")[0]
                    self.assertTrue(top in sys.stdlib_module_names or name == "phase127.v1"
                                    or name.startswith("phase127.v1."), (file.name, name))
                    self.assertNotIn(top, {"subprocess", "importlib", "ctypes", "runpy"})
                if isinstance(node, ast.Call):
                    call = ast.unparse(node.func).split(".")[-1]
                    self.assertNotIn(call, {"eval", "exec", "__import__", "system", "popen",
                                           "Popen", "execv", "execve", "posix_spawn"},
                                     (file.name, node.lineno))
