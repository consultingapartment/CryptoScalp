import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import common
import pre_entry_gate


class TestCrossPlatformWindowsAndLinuxLocks(unittest.TestCase):
    def test_posix_fcntl_backend_acquires_and_releases(self):
        if common.fcntl is None:
            self.skipTest("POSIX fcntl unavailable on this OS")
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / ".test.lock"
            with common.CrossPlatformFileLock(lp, backend_override="fcntl") as lk:
                self.assertEqual(lk.active_backend, "fcntl")
                self.assertTrue(lp.exists())

    def test_windows_msvcrt_backend_initializes_1byte_and_retries_lock(self):
        """Simulates native Windows Python where fcntl is None and msvcrt.locking is used."""
        fake_msvcrt = MagicMock()
        fake_msvcrt.LK_NBLCK = 2
        fake_msvcrt.LK_UNLCK = 0
        # First lock attempt raises OSError (locked by another Windows process), second succeeds!
        call_state = {"n": 0}
        def fake_locking(fd, mode, nbytes):
            self.assertEqual(nbytes, 1)
            if mode == fake_msvcrt.LK_NBLCK:
                call_state["n"] += 1
                if call_state["n"] == 1:
                    raise OSError("Resource temporarily locked")
        fake_msvcrt.locking.side_effect = fake_locking

        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / ".win.lock"
            with patch.object(common, "fcntl", None), patch.object(common, "msvcrt", fake_msvcrt):
                with common.CrossPlatformFileLock(lp, poll_interval_sec=0.005) as lk:
                    self.assertEqual(lk.active_backend, "msvcrt")
                    # Lock file MUST be initialized to >=1 byte for Windows msvcrt.locking!
                    self.assertGreaterEqual(lp.stat().st_size, 1)
                self.assertEqual(call_state["n"], 2)  # Retried once then locked
                # Verify unlock was called
                unlock_calls = [c for c in fake_msvcrt.locking.call_args_list if c[0][1] == fake_msvcrt.LK_UNLCK]
                self.assertEqual(len(unlock_calls), 1)

    def test_atomic_file_fallback_backend_works_without_fcntl_or_msvcrt(self):
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / ".fallback.lock"
            excl_p = lp.with_suffix(".lock.excl")
            with patch.object(common, "fcntl", None), patch.object(common, "msvcrt", None):
                with common.CrossPlatformFileLock(lp) as lk:
                    self.assertEqual(lk.active_backend, "atomic_file")
                    self.assertTrue(excl_p.exists())
                # Cleaned up on exit
                self.assertFalse(excl_p.exists())

    def test_windows_os_replace_transient_permission_error_retries_and_succeeds(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "tmp.csv"
            dst = Path(td) / "final.csv"
            src.write_text("a,b\n1,2\n", encoding="utf-8")

            real_replace = pre_entry_gate.os.replace
            attempts = {"n": 0}
            def flaky_replace(s, d):
                attempts["n"] += 1
                if attempts["n"] < 3:
                    raise PermissionError("WinError 5: Access is denied")
                return real_replace(s, d)

            with patch.object(pre_entry_gate.os, "replace", side_effect=flaky_replace):
                pre_entry_gate._atomic_replace_with_retry(str(src), dst, retries=5)
            self.assertEqual(attempts["n"], 3)
            self.assertTrue(dst.exists())
            self.assertIn("1,2", dst.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
