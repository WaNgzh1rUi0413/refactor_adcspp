import tensorflow as tf

from networks.layers.mmoe import MMoE


def test_mmoe_forward_pass():
    """
    测试MMoE的前向传播计算和输出形状
    """
    b = 32
    n = 100
    expert_hidden_units = [64, 32]
    task_nums = 2

    mmoe_layer = MMoE(
        expert_hidden_units=expert_hidden_units,
        expert_dropout=0.1,
        expert_deep_l2_reg_list=[1e-5, 1e-5],
        gate_hidden_units=[32],
        gate_dropout=0,
        gate_deep_l2_reg_list=0,
        expert_nums=4,
        task_nums=task_nums
    )

    inputs = tf.random.normal(shape=(b, n))
    outputs = mmoe_layer(inputs)

    # 验证输出数量
    assert len(outputs) == task_nums
    # 验证每个输出的形状
    for output in outputs:
        assert output.shape == (b, expert_hidden_units[-1])
