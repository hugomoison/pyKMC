from pykmc.log import _git_info


def test_git_info_outside_repository(tmp_path):
    assert _git_info(str(tmp_path)) == ("unknown", "unknown")
