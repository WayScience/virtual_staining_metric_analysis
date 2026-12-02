from utils.cli_utils import read_nonempty_lines


def test_read_nonempty_lines(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_bytes(b"  fov_b \r\n\r\n \t\r\n\tfov_a\t\r\nfov_b\r\n")
    assert read_nonempty_lines(path) == ["fov_b", "fov_a", "fov_b"]
    path.write_text(" \n\t\n", encoding="utf-8")
    assert read_nonempty_lines(str(path)) == []
