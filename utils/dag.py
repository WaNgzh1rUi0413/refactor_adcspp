from typing import Dict, Union, List
import logging


def parse_dependency(module_inputs: Union[Dict, List, str]) -> List[str]:
    """parse all dependent inputs
    :param module_inputs: dict|list|str
    :return: list
    """
    deps = []
    if isinstance(module_inputs, str):
        deps.append(module_inputs)
    elif isinstance(module_inputs, (list, tuple)):
        for item in module_inputs:
            deps.extend(parse_dependency(item))
    elif isinstance(module_inputs, dict):
        for val in module_inputs.values():
            deps.extend(parse_dependency(val))
    elif module_inputs is None:
        pass
    else:
        logging.warning(f'Unsupported module_inputs type: {type(module_inputs)}, module_inputs: {module_inputs}')
    return deps
