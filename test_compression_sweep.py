import math

from compression_sweep import learning_rate, variant_name


def test_variant_name_uses_compact_vocabulary_label() -> None:
    assert variant_name(4_000) == "bpe-4k"
    assert variant_name(16_000) == "bpe-16k"


def test_learning_rate_warms_up_then_decays() -> None:
    assert learning_rate(0) < learning_rate(99)
    assert math.isclose(learning_rate(99), 5e-4)
    assert learning_rate(2_000) < learning_rate(100)
    assert learning_rate(10_000) <= 5e-5
