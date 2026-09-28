"""Pipeline graph model — one import for everything (`from nims.graph import model as M`).

Block kinds (nims/graph/nodes/)
  DataNode        a raw file (or saved NIMS file) on disk             -> out
  ProcessorNode   one registered processing function                  in.. -> out..
  SinkNode        RAM (keep in memory) or Save (write to a file)      in -> out (passthrough)
  GroupNode       a sub-graph (subsystem) with its own ports          in.. -> out..
  GroupInputNode / GroupOutputNode   the ports of a group, inside its sub-graph

The Graph itself is in nims/graph/graph.py.
Processor -> Processor links are evaluated in sequence without storing anything.
Sinks are the only places where results are kept (RAM) or written (Save).
"""
from .graph import Graph, GraphError, Link
from .nodes import (DONE, ERROR, IDLE, MISSING, NODE_TYPES, RUNNING, STALE, DataNode, GroupInputNode, GroupNode,
                    GroupOutputNode, Node, ProcessorNode, SinkNode, new_id, node_from_dict)
