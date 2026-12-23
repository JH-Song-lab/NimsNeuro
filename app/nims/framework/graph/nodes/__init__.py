"""Block kinds of the pipeline graph (one kind per file)."""
from .base import DONE, ERROR, IDLE, MISSING, RUNNING, STALE, Node, new_id
from .data_node import DataNode
from .foreach_node import CurrentFileNode, ForEachNode, LoopOutputNode
from .group_node import GroupInputNode, GroupNode, GroupOutputNode
from .processor_node import ProcessorNode
from .sink_node import SinkNode

NODE_TYPES = {c.type_name: c for c in (DataNode, ProcessorNode, SinkNode, GroupNode,
                                       GroupInputNode, GroupOutputNode, ForEachNode, CurrentFileNode,
                                       LoopOutputNode)}


def node_from_dict(d: dict) -> Node:
    return NODE_TYPES[d["type"]].from_dict(d)
