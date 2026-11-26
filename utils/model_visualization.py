def create_dot_graph_from_module_cfg(
        modules: list, ignore_feautures: bool = False, max_input_degree: int = 10, 
        color: str = "#b69d53",
        include_params: bool = False):
    """
    基于module配置生成graphviz有向图(Digraph)
    :param modules: list, module列表
    :param ignore_feautures: bool, graph中是否忽略特征节点
    :param max_input_degree: int, graph的最大入度。如果某个节点入度超过此值，为了美观性，会只截取阈值内的节点
    :param color: str, 图的颜色，用'#' + RGB十六进制值的7位字符串表示。默认值："#b69d53"
    :param include_params: bool, 
    :return dot: Digraph object。可通过dot.render($filename, format='$format')生成svg、png、pdf等格式文件
    """
    # requires graphviz, refer to graphviz.readthedocs.io
    from graphviz import Digraph

    if max_input_degree is not None:
        max_input_degree = max(max_input_degree, 5)
    dot = Digraph()

    # collect all nodes
    all_nodes = set()
    for m in modules:
        name = m.get('name')
        node_text = '%s|%s' % (name, m.get('type'))
        if include_params and m.get('params'):
            node_text += '|' + str(m.get('params'))
        dot.node(
            name, 
            '{%s}' % node_text,
            shape='record', 
            fillcolor=color, 
            style='filled')
        all_nodes.add(name)

    for m in modules:
        module_inputs = m.get('inputs', [])
        # 处理不同类型的输入
        if isinstance(module_inputs, str):
            dependencies = [module_inputs]
        elif isinstance(module_inputs, list):
            dependencies = module_inputs
        elif isinstance(module_inputs, dict):
            dependencies = list(module_inputs.values())

        dependencies = [d.split('[')[0] for d in dependencies]

        # 如果输入节点太多，做一下截取避免输出图像太乱
        if max_input_degree and len(dependencies) > max_input_degree:
            head_num = int(round(max_input_degree * 0.6))
            tail_num = max_input_degree - head_num 
            dependencies = dependencies[:head_num] + \
                ['...'.join((dependencies[head_num], dependencies[-tail_num]))] + \
                    dependencies[-tail_num + 1:]

        for dep in dependencies:
            if dep in all_nodes or not ignore_feautures:
                dot.edge(dep, m.get('name'))
    return dot