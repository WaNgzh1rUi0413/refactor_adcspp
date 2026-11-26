import tensorflow as tf

from networks.layers.scale_and_shift import ScaleAndShift, SampleRateScale


def test_scale_and_shift_calculation():
    """
    测试ScaleAndShift层的计算逻辑 y = x * scale + shift
    """
    layer = ScaleAndShift(scale=2.0, shift=1.0)
    inputs = tf.constant([1.0, 2.0, 3.0])
    expected = tf.constant([3.0, 5.0, 7.0])  # 1*2+1, 2*2+1, 3*2+1

    output = layer(inputs)
    assert tf.reduce_all(tf.equal(output, expected)).numpy()


def test_sample_rate_scale_calculation():
    """
    测试SampleRateScale层的计算逻辑 pcxr_adjust = pred / (pred + (1 - pred) / sample_rate)
    """
    layer = SampleRateScale(sample_rate=0.1)
    inputs = tf.constant([0.2, 0.8])

    expected = tf.constant([0.02439, 0.28571], dtype=tf.float32)

    output = layer(inputs)
    assert tf.reduce_all(tf.abs(output - expected) < 1e-5).numpy()
