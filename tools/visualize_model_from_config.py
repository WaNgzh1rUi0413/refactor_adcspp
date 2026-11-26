import logging
import sys
sys.path.append('.')


if __name__ == '__main__':
    import argparse
    from utils.io import read_yml
    from utils.model_visualization import create_dot_graph_from_module_cfg
    
    parser = argparse.ArgumentParser()
    parser.add_argument('yml_path', help='path to a yaml config')
    parser.add_argument('save_path', help='path where the output figure will be saved')
    parser.add_argument('--format', default='svg', help='save format of output figure. e.g. png, svg')
    parser.add_argument('--ignore_features', action='store_true', help='not display feature nodes')
    args = parser.parse_args()
    cfg = read_yml(args.yml_path)
    save_path = args.save_path
    try:
        modules = cfg['model']['network']['modules']
    except KeyError as e:
        raise KeyError('Invalid yaml config file. Must have model.network.module field') from e

    dot = create_dot_graph_from_module_cfg(modules, args.ignore_features, include_params=False)
    dot.render(save_path, format=args.format, view=True)
    logging.warning('Model figure was saved to %s', save_path)
