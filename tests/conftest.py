import sys

import pytest


from utils.easydict import EasyDict


@pytest.fixture(scope="session")
def toy_model_cfg():
    """
    用于测试ranking_model的基本用例
    """
    cfg = EasyDict({
        "type": "RankingModel",
        "feature": {
            "type": "ToyFeatureOp",
            "num_sparse": 2,
            "output_dim": 8
        },
        "network": {
            "type": "DNN",
            "hidden_units": [64, 128]
        },
        "loss": {
            "type": "BinaryCrossentropy"
        },
        "optimizer": {
            "type": "Adam"
        },
        "metric": [
            {'type': 'AUC'}
        ]
    })
    return cfg


@pytest.fixture(scope='session')
def custom_model_cfg():
    """
    用于测试基于配置项的ranking_model的用例
    """
    config = {
        "type": "RankingModel",
        "feature": {
            "type": "ToyFeatureOp",
            "num_sparse": 2,
            "output_dim": 8
        },
        "network": {
            "name": "custom_network",
            "seq_interactions": [
                {
                    "name": "pooled_sparse_0",
                    "type": "SeqPoolingLayer",
                    "params": {"pooling_type": "mean", "pooling_weights": [0.1, 0.2, 0.3, 0.4]},
                    "inputs": "sparse_0"
                }
            ],
            "field_interactions": [],
            "modules": [
                {
                    "name": "deep",
                    "type": "MLP",
                    "params": {"hidden_units": [32, 16, 8]},
                    "inputs": "pooled_sparse_0"
                },
                {
                    "name": "wide",
                    "type": "MLP",
                    "params": {"hidden_units": [64]},
                    "inputs": "sparse_1"
                },
                {
                    "name": "concat_layer",
                    "type": "Concatenate",
                    "inputs": ["deep", "wide"]
                },
                {
                    "name": "raw_logit",
                    "type": "Dense",
                    "params": {"units": 1},
                    "inputs": "concat_layer"
                },
                {
                    "name": "logit",
                    "type": "Reshape",
                    "params": {"target_shape": [1]},
                    "inputs": "raw_logit"
                },
                {
                    "name": "pred",
                    "type": "Activation",
                    "params": {"activation": "sigmoid"},
                    "inputs": "logit"
                },
                {
                    "name": "pred_negative_sampling_calibrated",
                    "type": "SampleRateScale",
                    "params": {"sample_rate": 0.025},
                    "inputs": "pred"
                }
            ],
            # outputs 中一定要有pred结点，用于计算metric
            "outputs": {"pred": "pred", "logit": "logit",
                        "pred_negative_sampling_calibrated": "pred_negative_sampling_calibrated"}
        },
        "loss": {
            "name": "custom_loss",
            "losses": [
                {
                    "name": "output_regularization",
                    "type": "L2RegLoss",
                    "loss_weight": 0.01,
                    "inputs": {
                        "y_true": None,
                        "y_pred": "pred"
                    },
                },
                {
                    "name": "focal_bce",
                    "type": "BinaryFocalCrossentropy",
                    "params": {"gamma": 2.0},
                    "inputs": {
                        "y_true": "label",
                        "y_pred": "pred"
                    }
                    # "loss_weight": 0.01, # 不配置默认为 1.0
                },
                {
                    "name": "bce",
                    "type": "BinaryCrossentropy",
                    "inputs": {
                        "y_true": "label",
                        "y_pred": "pred"
                    }
                    # "loss_weight": 0.01, # 不配置默认为 1.0
                },
                {
                    "name": "bce_from_logits",
                    "type": "BinaryCrossentropy",
                    "params": {"from_logits": True},
                    "inputs": {
                        "y_true": "label",
                        "y_pred": "logit"
                    },
                    "loss_weight": 0.5,
                }
            ]
        },
        "optimizer": {
            "type": "Adam"
        },

        # 如果使用字典，那么 outputs 中一定要有 pred 结点， 输出中一定要有 label 字段
        "metric": [
            {
                'type': 'AUC',
                "params": {"name": "AUC"}
            },
            {'type': 'mse'},
            {'type': 'LogLoss'},
            {'type': 'PCOC'}
        ]
    }
    return EasyDict(config)


@pytest.fixture(scope='session')
def custom_pipeline_cfg():
    """
    用于全流水线测试的用例
    """
    return EasyDict({
        "run": {
            "steps": ['train', 'predict'],
            "log_level": "INFO"
        },
        "model": {
            "type": "RankingModel",
            "network": {
                "type": "DNN"
            },

            "feature": {
                "type": "FeatureProcessLayer",
                "special_conf": {
                    "creative_id": [
                        {
                            "alias": "creative_id1",
                            "embedding_method": {
                                "name": "CustomEmbedding",
                                "params": {
                                    "embedding_dim": 16
                                },
                            }
                        },
                        {
                            "alias": "creative_id2",
                            "embedding_method": {
                                "name": "CustomEmbedding",
                                "params": {
                                    "embedding_dim": 16
                                },
                            }
                        }
                    ]
                },
                "default_conf": {
                    "sparse": {
                        "embedding_method": {
                            "name": "CustomEmbedding",
                            "params": {
                                "embedding_dim": 16
                            },
                        }
                    },
                    "dense": {
                        "embedding_method": {
                            "name": "AutoDis",
                            "params": {
                                "embedding_size": 16
                            },
                        }
                    },
                    "sparse_seq": {
                        "embedding_method": {
                            "name": "CustomEmbedding",
                            "params": {
                                "embedding_dim": 16
                            },
                        }
                    },
                }
            },
            "loss": {
                "type": "BinaryCrossentropy"

            },
            "optimizer": {
                "type": "Adam"
            },
            "metric": [
            ]
        },
        "train": {
            "type": "Train",
            "epochs": 1,
            "batch_size": 8

        },
        "predict": {
            "type": "Predict",
            "batch_size": 32,
            "evaluator": {
                "metric": [
                    {'type': 'auc'},
                    {'type': 'logloss'},
                    {'type': 'pcoc'}
                ]
            }
        },
        "input": {
            "type": "TFRecordDataset",
            "input_column": {
                "sparse": [
                    {
                        "name": "creative_id",
                        "joint_name": "creative_joint",
                        "data_type": "int64",
                        "seqMaxLength": 1,
                        "maxIndex": 100
                    },
                    {
                        "name": "task_id",
                        "joint_name": "task_joint",
                        "data_type": "int64",
                        "seqMaxLength": 1,
                        "maxIndex": 100
                    },
                    {
                        "name": "app_class2#site_id",
                        "data_type": "int64",
                        "seqMaxLength": 1,
                        "maxIndex": 100
                    },
                    {
                        "name": "normalized_tag1_id",
                        "data_type": "int64",
                        "seqMaxLength": 1,
                        "maxIndex": 100
                    },
                ],
                "dense": [
                    {
                        "name": "aid_click_creative_id_cnt",
                        "data_type": "float32",
                        "seqMaxLength": 1,
                        "maxIndex": 100
                    },
                ],
                "sparse_seq": [
                    {
                        "name": "aid_click_creative_id_list",
                        "joint_name": "creative_joint",
                        "data_type": "int64",
                        "seqMaxLength": 5,
                        "maxIndex": 100
                    },
                ],
                "labels": [
                    {
                        "name": "label",
                        "data_type": "int64",
                        "seqMaxLength": 1,
                        "maxIndex": 2
                    }
                ],
                "extra_input": [
                    {
                        "name": "aid",
                        "data_type": "string",
                        "seqMaxLength": 2,
                        "maxIndex": 100
                    },
                    {
                        "name": "column_id",
                        "data_type": "string",
                        "seqMaxLength": 1,
                        "maxIndex": 100
                    },
                ]
            },
            "load_conf": {
                "cycle_length": 20,
                "block_length": 2,
                "num_parallel_calls": 4,
                "shuffle_buffer_size": 10,
                "shuffle_seed": 1,
                "batch_size": 5,
                "prefetch_size": 2,
                "compression_type": "GZIP",
                "parallel_load_method": "parallel_interleave",
                "buffer_size": 200
            }
        }
    })
