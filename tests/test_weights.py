"""Tests for the safetensors reader in custinfer.weights."""

import json
from pathlib import Path

import pytest

from custinfer.weights import LENGTH_FIELD_BYTES, read_header, read_tensor_bytes

# A small file with three tensors:
#   a = [1.0, -2.0]               in F32:  2 numbers of 4 bytes
#   b = [[1, 2, 3], [4, 5, 6]]    in BF16: 6 numbers of 2 bytes
#   c = [7.0]                     in BF16: 1 number of 2 bytes
HEADER = {
    "__metadata__": {"format": "pt"},
    "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
    "b": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [8, 20]},
    "c": {"dtype": "BF16", "shape": [1], "data_offsets": [20, 22]},
}
DATA = {
    "a": bytes.fromhex("0000803f000000c0"),
    "b": bytes.fromhex("803f004040408040a040c040"),
    "c": bytes.fromhex("e040"),
}
DATA_BYTES = 22


def file_content(header_text: bytes, data: bytes = b"") -> bytes:
    """Build the content of a safetensors file: length field, header, data."""
    length_field = len(header_text).to_bytes(LENGTH_FIELD_BYTES, "little")
    return length_field + header_text + data


@pytest.fixture
def small_file(tmp_path: Path) -> Path:
    """A correct file with the three tensors a, b and c."""
    header_text = json.dumps(HEADER).encode()
    # The writer pads the header with spaces to a multiple of 8 bytes.
    header_text += b" " * (-len(header_text) % 8)
    path = tmp_path / "small.safetensors"
    path.write_bytes(file_content(header_text, b"".join(DATA.values())))
    return path


def test_read_header(small_file: Path):
    header, header_length = read_header(small_file)

    assert header == HEADER
    file_size = small_file.stat().st_size
    assert header_length == file_size - LENGTH_FIELD_BYTES - DATA_BYTES


def test_read_header_accepts_a_file_without_tensors(tmp_path: Path):
    path = tmp_path / "empty.safetensors"
    path.write_bytes(file_content(b"{}"))

    assert read_header(path) == ({}, 2)


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"\x70\x00\x00\x00\x00", id="only 5 bytes"),
        pytest.param(b"\xff" * 8 + b"{}", id="length field far too large"),
        pytest.param((200).to_bytes(8, "little") + b'{"a":', id="header cut off"),
        # The length field says 15 bytes, but only 10 bytes follow it.
        pytest.param(file_content(b"{}" + b" " * 13)[:-5], id="5 bytes too short"),
    ],
)
def test_read_header_refuses_a_header_that_does_not_fit(tmp_path: Path, content):
    path = tmp_path / "damaged.safetensors"
    path.write_bytes(content)

    with pytest.raises(ValueError) as error:
        read_header(path)
    # The length check must find the problem, before the JSON reader runs.
    assert not isinstance(error.value, json.JSONDecodeError)


def test_read_header_refuses_a_header_that_is_not_json(tmp_path: Path):
    path = tmp_path / "damaged.safetensors"
    path.write_bytes(file_content(b'{"a": '))

    with pytest.raises(ValueError):
        read_header(path)


@pytest.mark.parametrize("name", ["a", "b", "c"])
def test_read_tensor_bytes(small_file: Path, name: str):
    assert read_tensor_bytes(small_file, name) == DATA[name]


@pytest.mark.parametrize("name", ["d", "__metadata__"])
def test_read_tensor_bytes_refuses_a_name_that_is_no_tensor(small_file: Path, name):
    with pytest.raises(KeyError, match="no tensor with the name"):
        read_tensor_bytes(small_file, name)


def test_read_tensor_bytes_on_a_file_that_is_cut_off(small_file: Path, tmp_path: Path):
    # Without the last byte of the file, tensor c has lost one of its 2 bytes.
    cut = tmp_path / "cut.safetensors"
    cut.write_bytes(small_file.read_bytes()[:-1])

    assert read_tensor_bytes(cut, "a") == DATA["a"]
    with pytest.raises(ValueError):
        read_tensor_bytes(cut, "c")


def test_reads_a_file_written_by_the_safetensors_library(tmp_path: Path):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    tensors = {
        "a": torch.tensor([1.0, -2.0], dtype=torch.float32),
        "b": torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.bfloat16),
        "c": torch.tensor([7.0], dtype=torch.bfloat16),
    }
    path = tmp_path / "official.safetensors"
    save_file(tensors, path, metadata={"format": "pt"})

    header, _ = read_header(path)
    assert header == HEADER
    for name, expected in DATA.items():
        assert read_tensor_bytes(path, name) == expected
