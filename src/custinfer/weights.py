"""Read weight files in the safetensors format.

A safetensors file has three parts:

1. 8 bytes that hold the length of the header, as an unsigned integer in
   little-endian byte order.
2. The header: a JSON object with one entry per tensor. An entry holds
   "dtype", "shape" and "data_offsets". The object can also hold the key
   "__metadata__", which is not a tensor.
3. The data: the raw bytes of all tensors. The offsets in the header count
   from the start of this part.
"""

import json
from pathlib import Path

# The size of the field at the start of the file that holds the header length.
LENGTH_FIELD_BYTES = 8


def read_header(path: Path) -> tuple[dict, int]:
    """Read the header of a safetensors file.

    Only the start of the file is read, never the tensor data.

    Args:
        path: The safetensors file.

    Returns:
        A pair (header, header_length). header maps the name of each tensor
        to a dictionary with "dtype", "shape" and "data_offsets". It can also
        hold the key "__metadata__", which is not a tensor. header_length is
        the length of the header in bytes.

    Raises:
        ValueError: If the header cannot fit into the file, or if it is not
            valid JSON.
    """
    with open(path, "rb") as f:
        length_field = f.read(LENGTH_FIELD_BYTES)
        header_length = int.from_bytes(length_field, byteorder="little")

        # Refuse a wrong length before reading: a damaged length field can
        # ask for far more bytes than the file has.
        file_size = path.stat().st_size
        if header_length > file_size - LENGTH_FIELD_BYTES:
            raise ValueError(
                f"{path}: the header length is {header_length:,d} bytes, "
                f"but the whole file has only {file_size:,d} bytes"
            )

        header_text = f.read(header_length)

    header = json.loads(header_text)
    return header, header_length


def read_tensor_bytes(path: Path, name: str) -> bytes:
    """Read the raw bytes of one tensor from a safetensors file.

    The function seeks to the tensor and reads only its bytes. The rest of
    the file is not read.

    Args:
        path: The safetensors file.
        name: The name of the tensor in the header, for example
            "lm_head.weight".

    Returns:
        The bytes of the tensor, exactly as they are stored in the file.

    Raises:
        KeyError: If the file has no tensor with this name.
        ValueError: If the file ends before the tensor ends.
    """
    header, header_length = read_header(path)
    if name == "__metadata__" or name not in header:
        raise KeyError(f"{path}: the file has no tensor with the name {name!r}")
    begin, end = header[name]["data_offsets"]

    # The offsets count from the start of the data part.
    position = LENGTH_FIELD_BYTES + header_length + begin
    with open(path, "rb") as f:
        f.seek(position)
        data = f.read(end - begin)

    # read() gives fewer bytes, without an error, if the file ends early.
    if len(data) < end - begin:
        raise ValueError(
            f"{path}: the file ends before the tensor {name!r} ends "
            f"(expected {end - begin:,d} bytes, got {len(data):,d} bytes)"
        )
    return data
