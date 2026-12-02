"""Session setup shared by all tests."""

import atexit
import os
import shutil
import tempfile

# kMCpy caches its numba functions on disk. Numba checks only the file of
# each cached function, so after an edit to a function it calls from another
# file, a cache from an earlier run could still be used. Tests compile into
# a fresh directory instead (set before anything imports numba).
if "NUMBA_CACHE_DIR" not in os.environ:
    _cache_dir = tempfile.mkdtemp(prefix="kmcpy-numba-cache-")
    os.environ["NUMBA_CACHE_DIR"] = _cache_dir
    atexit.register(shutil.rmtree, _cache_dir, ignore_errors=True)
