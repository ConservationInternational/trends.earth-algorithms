import contextvars

import pytest

pytest.importorskip("osgeo.gdal")

from te_algorithms.gdal import util

_job = contextvars.ContextVar("job", default=None)


def test_context_thread_pool_runs_tasks_in_submitter_context():
    token = _job.set("job-a")
    try:
        with util.ContextThreadPoolExecutor(max_workers=2) as executor:
            from_submit = executor.submit(_job.get).result()
            from_map = list(executor.map(lambda _: _job.get(), range(4)))
    finally:
        _job.reset(token)

    assert from_submit == "job-a"
    assert from_map == ["job-a"] * 4
