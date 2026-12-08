"""
Đọc checkpoint TensorFlow (định dạng V2: *.index + *.data-00000-of-00001)
mà KHÔNG cần cài TensorFlow.

Định dạng:
  - file .index là một "SSTable" (giống LevelDB): các block chứa cặp key -> value,
    key = tên biến (vd "model/conv2d_1/W_conv2d"), value = BundleEntryProto (protobuf)
    mô tả dtype, shape, offset, size của tensor trong file .data
  - file .data là các byte thô của tensor nối liền nhau (little-endian).

File này chỉ phục vụ việc chuyển model public (TensorLayer) sang PyTorch.
"""
import struct
import numpy as np

DTYPES = {1: np.float32, 2: np.float64, 3: np.int32, 9: np.int64, 10: np.bool_}


def _varint(buf, pos):
    result, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def _parse_proto(buf):
    """Protobuf decoder tối giản: trả về dict field_number -> list giá trị."""
    out, pos = {}, 0
    while pos < len(buf):
        key, pos = _varint(buf, pos)
        field, wtype = key >> 3, key & 7
        if wtype == 0:
            val, pos = _varint(buf, pos)
        elif wtype == 1:
            val = buf[pos:pos + 8]; pos += 8
        elif wtype == 2:
            ln, pos = _varint(buf, pos)
            val = buf[pos:pos + ln]; pos += ln
        elif wtype == 5:
            val = buf[pos:pos + 4]; pos += 4
        else:
            raise ValueError(f"wire type {wtype} không hỗ trợ")
        out.setdefault(field, []).append(val)
    return out


def _read_block(data, offset, size):
    """Đọc 1 block SSTable -> list (key, value). Block có prefix-compression cho key."""
    block = data[offset:offset + size]
    num_restarts = struct.unpack("<I", block[-4:])[0]
    end = len(block) - 4 - 4 * num_restarts
    pos, last_key, items = 0, b"", []
    while pos < end:
        shared, pos = _varint(block, pos)
        non_shared, pos = _varint(block, pos)
        vlen, pos = _varint(block, pos)
        key = last_key[:shared] + block[pos:pos + non_shared]
        pos += non_shared
        items.append((key, block[pos:pos + vlen]))
        pos += vlen
        last_key = key
    return items


def read_checkpoint(prefix):
    """prefix = đường dẫn không đuôi, vd 'model_15_15_5/best_policy.model'.
    Trả về dict tên -> numpy array."""
    index = open(prefix + ".index", "rb").read()
    data = open(prefix + ".data-00000-of-00001", "rb").read()

    footer = index[-48:]
    assert footer[-8:] == bytes.fromhex("57fb808b247547db"), "Sai magic number SSTable"
    _, p = _varint(footer, 0)          # metaindex offset
    _, p = _varint(footer, p)          # metaindex size
    idx_off, p = _varint(footer, p)
    idx_size, p = _varint(footer, p)

    tensors = {}
    for _, handle in _read_block(index, idx_off, idx_size):
        b_off, q = _varint(handle, 0)
        b_size, _ = _varint(handle, q)
        for key, val in _read_block(index, b_off, b_size):
            if key == b"":             # header của bundle
                continue
            entry = _parse_proto(val)
            dtype = DTYPES[entry.get(1, [1])[0]]
            shape = []
            if 2 in entry:
                for dim in _parse_proto(entry[2][0]).get(2, []):
                    shape.append(_parse_proto(dim).get(1, [0])[0])
            offset = entry.get(4, [0])[0]
            size = entry.get(5, [0])[0]
            arr = np.frombuffer(data[offset:offset + size], dtype=dtype).reshape(shape)
            tensors[key.decode()] = arr.copy()
    return tensors


if __name__ == "__main__":
    import sys
    for name, arr in sorted(read_checkpoint(sys.argv[1]).items()):
        print(f"{name:70s} {arr.dtype} {arr.shape}")
