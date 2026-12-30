"""Download of the MERRA-2 ancillary files, without network."""

from __future__ import annotations

import pytest
import requests


def test_the_suite_cannot_reach_the_network():
    with pytest.raises(AssertionError, match="network"):
        requests.get("https://example.com", timeout=1)
