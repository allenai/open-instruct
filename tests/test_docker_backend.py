"""Unit tests for DockerBackend with a mock container."""

import tarfile
import time
import unittest
from unittest.mock import MagicMock

from open_instruct.environments.backends import DockerBackend


class TestDockerBackendWriteFile(unittest.TestCase):
    def test_write_file_sets_current_mtime(self):
        backend = DockerBackend()
        backend._container = MagicMock()

        before = time.time()
        backend.write_file("/testbed/main.c", "int main() {}")

        directory, archive = backend._container.put_archive.call_args.args
        with tarfile.open(fileobj=archive) as tar:
            member = tar.getmember("main.c")
        self.assertEqual(directory, "/testbed")
        self.assertGreaterEqual(member.mtime, before - 1)
        self.assertLessEqual(member.mtime, time.time() + 1)


if __name__ == "__main__":
    unittest.main()
