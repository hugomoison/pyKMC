import pytest
from pydantic import ValidationError

from pykmc.config import EventSearchConfig


def test_active_volume_requires_rmov_and_rbuff():
    with pytest.raises(ValidationError, match="requires rbuff"):
        EventSearchConfig(style="partn", nsearch=10, active_volume=True, rmov=15.0)
