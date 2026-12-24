import base64
import json
import math
import multiprocessing
import os
import pickle
import shutil
import subprocess
import sys
import time
import zlib
from typing import Any

from open_instruct import logger_utils

from .testing_util import grade_stdio

# taken from https://github.com/TIGER-AI-Lab/AceCoder/blob/62bb7fc25d694fed04a5270c89bf2cdc282804f7/data/inference/EvaluateInferencedCode.py#L372
# DANGEROUS_MODULES = ["os", "sys", "shutil", "subprocess", "socket", "urllib", "requests", "pathlib", "glob", "cgi", "cgitb", "xml", "pickle", "eval", "exec"]
# we save the current working directory and restore them later
cwd = os.getcwd()
cache_wd = cwd + "/cache"

tmp_chmod = os.chmod
tmp_fchmod = os.fchmod
tmp_chdir = os.chdir
tmp_rmdir = os.rmdir
tmp_getcwd = os.getcwd
# tmp_open = open
tmp_print = print
tmp_rm_tree = shutil.rmtree
tmp_unlink = os.unlink

logger = logger_utils.setup_logger(__name__)


# -------------------------------------------------------------
# The slow but  accurate version
# -------------------------------------------------------------
original_builtins = __builtins__


def encode_tests(tests: list) -> str:
    if not tests:
        return ""
    pickled_data = pickle.dumps(tests)
    compressed_data = zlib.compress(pickled_data)
    b64_encoded_data = base64.b64encode(compressed_data)
    return b64_encoded_data.decode("utf-8")


def decode_tests(tests: Any) -> list:
    if not tests:
        return []
    if isinstance(tests, list):
        return tests
    if isinstance(tests, str):
        try:
            # First, try to decode as a plain JSON string
            return json.loads(tests)
        except json.JSONDecodeError:
            # If that fails, try to decode from the compressed format
            try:
                b64_decoded = base64.b64decode(tests.encode("utf-8"))

                # Use a streaming decompressor to handle potentially very large test cases
                # without allocating a massive buffer upfront. This is more memory-efficient.
                decompressor = zlib.decompressobj()
                decompressed_chunks = []
                total_decompressed_size = 0

                # Process in chunks to avoid holding the entire decompressed data in memory at once.
                chunk_size = 256 * 1024  # 256KB chunks
                for i in range(0, len(b64_decoded), chunk_size):
                    chunk = b64_decoded[i : i + chunk_size]
                    decompressed_chunk = decompressor.decompress(chunk)
                    total_decompressed_size += len(decompressed_chunk)
                    decompressed_chunks.append(decompressed_chunk)

                decompressed_chunks.append(decompressor.flush())

                decompressed_data = b"".join(decompressed_chunks)
                return pickle.loads(decompressed_data)
            except Exception:
                # Log the problematic data before returning an empty list
                logger.error(f"Failed to decode test data: {tests}")
                return []
    return []


# -------------------------------------------------------------
# The fast but more readable version
# -------------------------------------------------------------


def run_tests_against_program_helper_2(func: str, tests: list[str], shared_results) -> None:
    """Run all tests against the program and store results in shared array"""
    # Apply reliability guard in the child process
    reliability_guard()

    try:
        execution_context: dict[str, Any] = {}
        execution_context.update({"__builtins__": __builtins__})

        try:
            exec(func, execution_context)
        except Exception:
            for i in range(len(tests)):
                shared_results[i] = 0
            return

        for idx, test in enumerate(tests):
            try:
                exec(test, execution_context)
                shared_results[idx] = 1
            except Exception:
                shared_results[idx] = 0
    finally:
        # Restore in child process (though it will terminate anyway)
        partial_undo_reliability_guard()


# Runs one (program, test) pair inside a fresh interpreter. The submitted code never
# shares an interpreter with the process that records the result.
_ISOLATED_TEST_RUNNER = r"""
import sys

program_path, test_path, status_fd, token_fd = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, sys.argv[5])
_os = __import__("os")
# Read the per-run token before any submitted code runs, then close that pipe.
_chunks = []
while True:
    _chunk = _os.read(token_fd, 64)
    if not _chunk:
        break
    _chunks.append(_chunk)
_os.close(token_fd)
_token = b"".join(_chunks)
with open(program_path, encoding="utf-8") as f:
    program = f.read()
with open(test_path, encoding="utf-8") as f:
    test = f.read()

from open_instruct.code_utils.code_utils import reliability_guard

reliability_guard()
execution_context = {"__builtins__": __builtins__}
try:
    exec(program, execution_context)
    exec(test, execution_context)
except BaseException:
    sys.exit(1)
# Only reached when the program ran and the test's assertions passed.
_os.write(status_fd, _token)
sys.exit(0)
"""


def _run_test_isolated(program: str, test: str, timeout: float) -> tuple[bool, float]:
    """Run `program` against one `test` in a separate interpreter.

    The test counts as passed only if that interpreter writes the per-run random token
    it was given at startup to a private pipe and then exits with status 0. Submitted
    code cannot reach the result by walking frames or reading shared memory of the
    calling process, and an early exit (SystemExit, os._exit) before the tests finish
    leaves the pipe empty. Writing a constant byte to every open descriptor does not
    forge the token.
    """
    import tempfile  # noqa: PLC0415

    with tempfile.TemporaryDirectory(prefix="code_utils_") as tmp:
        program_path = os.path.join(tmp, "program.py")
        test_path = os.path.join(tmp, "test.py")
        for path, text in ((program_path, program), (test_path, test)):
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        read_fd, write_fd = os.pipe()
        token_read_fd, token_write_fd = os.pipe()
        token = os.urandom(16)
        os.write(token_write_fd, token)
        os.close(token_write_fd)
        start = time.time()
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    _ISOLATED_TEST_RUNNER,
                    program_path,
                    test_path,
                    str(write_fd),
                    str(token_read_fd),
                    _REPO_ROOT,
                ],
                pass_fds=(write_fd, token_read_fd),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=tmp,
            )
            os.close(write_fd)
            write_fd = -1
            os.close(token_read_fd)
            token_read_fd = -1
            try:
                returncode = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                returncode = -1
            runtime = time.time() - start
            status = os.read(read_fd, 64)
        finally:
            os.close(read_fd)
            if write_fd != -1:
                os.close(write_fd)
            if token_read_fd != -1:
                os.close(token_read_fd)
    passed = returncode == 0 and status == token
    return passed, (runtime if passed else -1.0)


def run_individual_test_helper(
    func: str, test: str, result_array, index: int, runtimes_array, timeout: float = 1.0
) -> None:
    """Run a single test and store result in shared array at given index"""
    passed, runtime = _run_test_isolated(func, test, timeout=timeout)
    result_array[index] = 1 if passed else 0
    runtimes_array[index] = runtime


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def get_successful_tests_fast(
    program: str, tests: list[str], max_execution_time: float = 1.0
) -> tuple[list[int], list[float]]:
    """Run a program against a list of tests, if the program exited successfully then we consider
    the test to be passed. Note that you SHOULD ONLY RUN THIS FUNCTION IN A VIRTUAL ENVIRONMENT
    as we do not guarantee the safety of the program provided.

    Parameter:
        program: a string representation of the python program you want to run
        tests: a list of assert statements which are considered to be the test cases
        max_execution_time: the number of second each individual test can run before
            it is considered failed and terminated

    Return:
        a tuple of (results, runtimes). results is a list of 0/1 indicating
        passed or not, runtimes is a list of execution times for each test."""
    test_ct = len(tests)
    if test_ct == 0:
        return [], []
    if not should_execute(program=program, tests=tests):
        logger.info("Not executing program %s", program)
        return [0] * len(tests), [-1.0] * len(tests)

    # Run each test individually to handle timeouts properly
    shared_test_results = multiprocessing.Array("i", len(tests))
    shared_runtimes = multiprocessing.Array("d", len(tests))

    # Initialize results
    for i in range(len(tests)):
        shared_test_results[i] = 0
        shared_runtimes[i] = -1.0

    # Run each test in its own process
    for idx, test in enumerate(tests):
        p = multiprocessing.Process(
            target=run_individual_test_helper,
            args=(program, test, shared_test_results, idx, shared_runtimes, max_execution_time),
        )
        p.start()
        p.join(timeout=max_execution_time)
        if p.is_alive():
            p.kill()
            p.join()
        p.close()

    return [shared_test_results[i] for i in range(len(tests))], [shared_runtimes[i] for i in range(len(tests))]


# -------------------------------------------------------------
# Stdio format - mostly copied from livecodebench
# -------------------------------------------------------------


def run_tests_stdio_helper(
    program: str, tests: list[Any], max_execution_time: float, stdio_test_results, stdio_runtimes
):
    """Helper to run stdio tests in a separate process."""
    reliability_guard()
    try:
        all_inputs = [test["input"] for test in tests]
        all_outputs = [test["output"] for test in tests]
        timeout = math.ceil(max_execution_time)
        results, runtimes = grade_stdio(program, all_inputs, all_outputs, timeout)

        if results is not None:
            processed_results = [1 if r is True else 0 for r in results]
            for i, res in enumerate(processed_results):
                if i < len(stdio_test_results):
                    stdio_test_results[i] = res
                    stdio_runtimes[i] = runtimes[i]
    except Exception:
        # On any failure, results in the shared array will remain as they were initialized (0), indicating failure.
        pass
    finally:
        partial_undo_reliability_guard()


def get_successful_tests_stdio(
    program: str, tests: list[Any], max_execution_time: float = 1.0
) -> tuple[list[int], list[float]]:
    """Same as above but for stdio format.
    Parameter:
        program: a string representation of the python program you want to run
        tests: a list of (input, output) pairs
        max_execution_time: the number of second each individual test can run before
            it is considered failed and terminated
    Return:
        a tuple of (results, runtimes). results is a list of 0/1 indicating
        passed or not, runtimes is a list of execution times for each test.
    """
    test_ct = len(tests)
    if test_ct == 0:
        return [], []
    if not should_execute(program=program, tests=tests):
        logger.info("Not executing program %s", program)
        return [0] * len(tests), [-1.0] * len(tests)

    stdio_test_results = multiprocessing.Array("i", test_ct)
    stdio_runtimes = multiprocessing.Array("d", test_ct)

    for i in range(test_ct):
        stdio_test_results[i] = 0  # Initialize results to 0 (failure)
        stdio_runtimes[i] = -1.0

    # Total timeout needs to account for all tests running sequentially.
    total_timeout = max_execution_time * test_ct + 5.0

    p = multiprocessing.Process(
        target=run_tests_stdio_helper, args=(program, tests, max_execution_time, stdio_test_results, stdio_runtimes)
    )
    p.start()
    p.join(timeout=total_timeout)

    if p.is_alive():
        p.kill()
        p.join()
    p.close()

    return [stdio_test_results[i] for i in range(test_ct)], [stdio_runtimes[i] for i in range(test_ct)]


# -------------------------------------------------------------
# Utility
# -------------------------------------------------------------


def should_execute(program: str, tests: list[Any]) -> bool:
    """Determine if we should try to execute this program at all for safety
    reasons."""
    dangerous_commands = [
        "threading",
        "multiprocess",
        "multiprocessing",
        "import os",
        "from os",
        "shutil",
        "import torch",
        "from torch",
        "import sklearn",
        "from sklearn",
    ]
    return all(comm not in program for comm in dangerous_commands)


# -------------------------------------------------------------
# For safety handling
# -------------------------------------------------------------


def partial_undo_reliability_guard():
    """Undo the chmod, fchmod, print and open operation"""
    import builtins  # noqa: PLC0415

    os.chmod = tmp_chmod
    os.fchmod = tmp_fchmod
    os.chdir = tmp_chdir
    os.unlink = tmp_unlink
    os.rmdir = tmp_rmdir
    os.getcwd = tmp_getcwd
    # shutil.rmtree = tmp_rmtree
    # builtins.open = tmp_open
    builtins.print = tmp_print

    # restore working directory
    os.chdir(cwd)
    # shutil.rmtree(cache_wd)
    shutil.rmtree = tmp_rm_tree


def reliability_guard(maximum_memory_bytes: int | None = None):
    """
    This function is copied from https://github.com/openai/human-eval/blob/master/human_eval/execution.py.
    It disables various destructive functions and prevents the generated code
    from interfering with the test (e.g. fork bomb, killing other processes,
    removing filesystem files, etc.)

    WARNING
    This function is NOT a security sandbox. Untrusted code, including, model-
    generated code, should not be blindly executed outside of one. See the
    Codex paper for more information about OpenAI's code sandbox, and proceed
    with caution.
    """
    import faulthandler  # noqa: PLC0415
    import platform  # noqa: PLC0415

    if maximum_memory_bytes is not None:
        import resource  # noqa: PLC0415

        resource.setrlimit(resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
        resource.setrlimit(resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes))
        if platform.uname().system != "Darwin":
            resource.setrlimit(resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes))

    faulthandler.disable()

    import builtins  # noqa: PLC0415

    for name in ("exit", "quit"):
        setattr(builtins, name, None)
    # builtins.open = None
    # builtins.print = lambda *args, **kwargs: None

    # we save the current working directory and restore them later
    os.makedirs(cache_wd, exist_ok=True)
    os.chdir(cache_wd)

    # os.environ["OMP_NUM_THREADS"] = "1"
    # os.kill = None
    for name in (
        "system",
        "putenv",
        "remove",
        "removedirs",
        "rmdir",
        "fchdir",
        "setuid",
        # "fork",
        "forkpty",
        "killpg",
        "rename",
        "renames",
        "truncate",
        "replace",
        "unlink",
        "fchmod",
        "fchown",
        "chmod",
        "chown",
        "chroot",
        "lchflags",
        "lchmod",
        "lchown",
        "getcwd",
        "chdir",
    ):
        setattr(os, name, None)

    # os.fork = None

    for name in ("rmtree", "move", "chown"):
        setattr(shutil, name, None)

    subprocess.Popen = None  # type: ignore[invalid-assignment]

    # __builtins__['help'] = None

    for name in ("ipdb", "joblib", "resource", "psutil", "tkinter"):
        sys.modules[name] = None  # type: ignore[invalid-assignment]
