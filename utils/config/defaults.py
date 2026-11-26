from utils.easydict import EasyDict

DEFAULTS = EasyDict({
    # pipeline相关配置
    "run": {
        "steps": ['train', 'predict'],  # train/predict/mcp/clean
        "log_level": "INFO",
    },

    "model": {
        "type": "RankingModel",
        "feature": {
            "type": "ToyFeatureOp",
            "num_sparse": 2,
            "output_dim": 8,
            "outputs": {
            }
        },
        "network": {
            "type": "DNN"
        },

        "loss": {
            "type": "BinaryCrossentropy"
        },
        "optimizer": {
            "type": "Adam"
        },
        "metrics": ["accuracy"]
    },
    "data": {
        "type": "TFRecordReader",
        "feature": ''
    },
    "train": {
        "type": 'Train',
        # train下面的所有字段打包为一个字典，作为TrainTask类的构造入参
        "epochs": 2,
        "batch_size": 10000
    },
    "predict": {
        "type": "Predict",
        'save_result': True,
        'batch_size': 10000
    }
}
)
