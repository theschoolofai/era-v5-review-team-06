"""CPU-only regression tests for the public vocab_meta cache contract.

No tokenizer, training model, external fixture, or CUDA execution is needed.
Expected metadata is derived from token byte lists using Python sorting/loops,
independently of the production NumPy implementation and cache representation.
"""
import math

import pytest
import torch
from torch import nn

from v5.kernels.kas_head._common import vocab_meta


ORDERS = ("length_bytes", "bytes", "none")
SOURCES = ("lengths", "indices", "offsets")
TOKENS = (
    (9, 10),
    (1,),
    (9,),
    (1, 255, 0),
    tuple([255] * 32),
    (0, 255),
    (9, 10),  # Duplicate tokens pin stable ordering of tied vocabulary rows.
)


class ByteTableHead(nn.Module):
    """Only the three CPU buffers consumed by vocab_meta; no fake model math."""

    def __init__(self, tokens=TOKENS):
        super().__init__()
        lengths, indices, offsets = _table_tensors(tokens)
        self.register_buffer("lengths", lengths)
        self.register_buffer("indices", indices)
        self.register_buffer("offsets", offsets)


def _table_tensors(tokens):
    lengths = [len(token) for token in tokens]
    indices = [position * 256 + byte
               for token in tokens for position, byte in enumerate(token)]
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    return tuple(torch.tensor(values, dtype=torch.int64, device="cpu")
                 for values in (lengths, indices, offsets))


def _assert_metadata(meta, tokens, block_v, order):
    """Check all kernel-facing metadata against a byte-list definition."""
    if order == "none":
        permutation = list(range(len(tokens)))
    elif order == "bytes":
        permutation = sorted(range(len(tokens)), key=lambda i: tuple(tokens[i]))
    else:
        permutation = sorted(range(len(tokens)), key=lambda i: (len(tokens[i]), tuple(tokens[i])))
    inverse = [0] * len(tokens)
    for sorted_id, original_id in enumerate(permutation):
        inverse[original_id] = sorted_id

    lengths = [len(tokens[i]) for i in permutation]
    cells = []
    for original_id in permutation:
        token = tokens[original_id]
        cells.append([position * 256 + byte for position, byte in enumerate(token)]
                     + [0] * (32 - len(token)))
    tile_maxlen = [max(lengths[start:start + block_v])
                   for start in range(0, len(tokens), block_v)]
    length_order = sorted(range(len(tokens)), key=lambda i: lengths[i])
    length_values = sorted(set(lengths))
    starts, ends, cursor = [], [], 0
    for length in length_values:
        starts.append(cursor)
        cursor += lengths.count(length)
        ends.append(cursor)

    expected = {
        "perm": (permutation, torch.int64),
        "inv": (inverse, torch.int64),
        "cells": (cells, torch.int32),
        "lengths": (lengths, torch.int32),
        "tile_maxlen": (tile_maxlen, torch.int32),
        "len_order": (length_order, torch.int64),
        "len_values": (length_values, torch.int64),
        "len_starts": (starts, torch.int64),
        "len_ends": (ends, torch.int64),
    }
    for name, (values, dtype) in expected.items():
        actual = getattr(meta, name)
        assert actual.device.type == "cpu"
        assert actual.dtype == dtype
        torch.testing.assert_close(
            actual, torch.tensor(values, dtype=dtype, device="cpu"), rtol=0, atol=0)
    assert meta.rsqrt.dtype == torch.float32
    assert meta.rsqrt.device.type == "cpu"
    torch.testing.assert_close(
        meta.rsqrt,
        torch.tensor([1 / math.sqrt(length) for length in lengths], dtype=torch.float32),
        rtol=1e-7, atol=0,
    )
    assert meta.block_v == block_v
    assert meta.order == order


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("block_v", [2, 4, 128])
def test_unchanged_table_reuses_correct_metadata(order, block_v):
    head = ByteTableHead()
    first = vocab_meta(head, block_v=block_v, order=order)
    _assert_metadata(first, TOKENS, block_v, order)
    # Derived tables must survive a genuine cache hit.
    sentinel = object()
    first.cache["test_derived_table"] = sentinel
    assert vocab_meta(head, block_v=block_v, order=order) is first
    assert first.cache["test_derived_table"] is sentinel


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("source", SOURCES)
def test_inplace_write_to_each_source_invalidates_metadata(source, order):
    head = ByteTableHead()
    old = vocab_meta(head, block_v=4, order=order)
    old.cache["test_derived_table"] = object()
    # A same-value write is intentional: it independently exercises each
    # tensor's write invalidation while keeping a valid table throughout.
    # A changed length/offset alone would make the ragged table inconsistent.
    source_tensor = getattr(head, source)
    source_tensor.copy_(source_tensor.clone())
    new = vocab_meta(head, block_v=4, order=order)
    assert new is not old
    assert new.cache == {}, "derived tables from the previous source must not survive"
    _assert_metadata(new, TOKENS, 4, order)
    assert vocab_meta(head, block_v=4, order=order) is new


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("source", SOURCES)
def test_replacing_each_source_invalidates_metadata(source, order):
    head = ByteTableHead()
    old = vocab_meta(head, block_v=4, order=order)
    old.cache["test_derived_table"] = object()
    # A clone has identical content but independent identity/storage. Replacement
    # must invalidate even when no source values have changed.
    original = getattr(head, source)
    replacement = original.clone()
    assert replacement.data_ptr() != original.data_ptr()
    setattr(head, source, replacement)
    new = vocab_meta(head, block_v=4, order=order)
    assert new is not old
    assert new.cache == {}
    _assert_metadata(new, TOKENS, 4, order)
    assert vocab_meta(head, block_v=4, order=order) is new


@pytest.mark.parametrize("order", ORDERS)
def test_changed_byte_rebuilds_cells_and_vocabulary_order(order):
    head = ByteTableHead()
    old = vocab_meta(head, block_v=4, order=order)
    changed = list(TOKENS)
    changed[0] = (255, 10)
    head.indices[0] = 255
    new = vocab_meta(head, block_v=4, order=order)
    assert new is not old
    _assert_metadata(new, changed, 4, order)
    _assert_metadata(old, TOKENS, 4, order)  # Previous snapshots are not overwritten.


@pytest.mark.parametrize("order", ORDERS)
def test_valid_ragged_table_edit_rebuilds_length_segments(order):
    head = ByteTableHead()
    old = vocab_meta(head, block_v=4, order=order)
    # Move a byte between the first two tokens: total byte count and buffer
    # shapes stay fixed, but lengths, offsets and cell ownership all change.
    changed = list(TOKENS)
    changed[0], changed[1] = (9,), (1, 10)
    for name, values in zip(SOURCES, _table_tensors(changed)):
        getattr(head, name).copy_(values)
    new = vocab_meta(head, block_v=4, order=order)
    assert new is not old
    _assert_metadata(new, changed, 4, order)
    _assert_metadata(old, TOKENS, 4, order)


def test_order_and_tile_settings_keep_separate_reusable_entries():
    head = ByteTableHead()
    entries = {}
    for order in ORDERS:
        for block_v in (2, 4):
            meta = vocab_meta(head, block_v=block_v, order=order)
            _assert_metadata(meta, TOKENS, block_v, order)
            entries[order, block_v] = meta
    assert len({id(meta) for meta in entries.values()}) == len(entries)
    assert not torch.equal(entries["none", 2].perm, entries["bytes", 2].perm)
    assert not torch.equal(entries["bytes", 2].perm, entries["length_bytes", 2].perm)
    for (order, block_v), meta in entries.items():
        assert vocab_meta(head, block_v=block_v, order=order) is meta


def test_table_mutation_lazily_invalidates_every_cached_configuration():
    head = ByteTableHead()
    settings = [(order, block_v) for order in ORDERS for block_v in (2, 4)]
    previous = {setting: vocab_meta(head, order=setting[0], block_v=setting[1])
                for setting in settings}
    changed = list(TOKENS)
    changed[0] = (255, 10)
    head.indices[0] = 255
    for order, block_v in settings:
        new = vocab_meta(head, order=order, block_v=block_v)
        assert new is not previous[order, block_v]
        _assert_metadata(new, changed, block_v, order)
        assert vocab_meta(head, order=order, block_v=block_v) is new


def test_heads_do_not_share_metadata_or_derived_caches():
    left, right = ByteTableHead(), ByteTableHead()
    a, b = vocab_meta(left, block_v=4), vocab_meta(right, block_v=4)
    assert a is not b
    a.cache["left_only"] = object()
    assert b.cache == {}
    left.indices[0] = 255
    rebuilt = vocab_meta(left, block_v=4)
    changed = list(TOKENS)
    changed[0] = (255, 10)
    _assert_metadata(rebuilt, changed, 4, "length_bytes")
    assert vocab_meta(right, block_v=4) is b
    _assert_metadata(b, TOKENS, 4, "length_bytes")