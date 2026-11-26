from .tfrecord_dataset import TFRecordDataset
from .toy_dataset import ToyDataset

mapping = {
    "TFRecordDataset": TFRecordDataset,
    "ToyDataset": ToyDataset
}


class DatasetBuilder(object):
    @classmethod
    def build(cls, cfg):
        reader_type = cfg.type
        if reader_type not in mapping:
            raise ValueError(f'Unknown reader: `{reader_type}`')
        return mapping.get(reader_type)(cfg)
