from .pipeline import AbstractPipeline, AdsRecPipeline


class PipelineBuilder:
    """
    流水线工厂类
    """

    @classmethod
    def build(cls, cfg) -> AbstractPipeline:
        """
        构建流水线实例
        :param cfg: EasyDict
        :return AbstractPipeline具体类的实例
        """
        pipeline_type = cfg.get('type', 'AdsRecPipeline')
        if pipeline_type == 'AdsRecPipeline':
            return AdsRecPipeline(cfg, cfg.run.steps)
        else:
            raise ValueError(f'Unknown pipeline `{pipeline_type}`')
