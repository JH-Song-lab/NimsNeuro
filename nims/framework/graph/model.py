"""Pipeline graph model — one import for everything (`from nims.framework.graph import model as M`).

Block kinds (nims/framework/graph/nodes/)
  DataNode        a raw file (or saved NIMS file) on disk             -> out
  ProcessorNode   one registered processing function                  in.. -> out..
  SinkNode        RAM (keep in memory) or Save (write to a file)      in -> out (passthrough)
  GroupNode       a sub-graph (subsystem) with its own ports          in.. -> out..
  GroupInputNode / GroupOutputNode   the ports of a group, inside its sub-graph
  ForEachNode     "For each file" loop frame: the blocks inside run once per recording   -> tables, status
  CurrentFileNode / LoopOutputNode   the current recording / a table leaving the loop, inside a frame
  Note            a sticky note (Graph.notes, not a block: the engine never sees it)

The Graph itself is in nims/framework/graph/graph.py.
Processor -> Processor links are evaluated in sequence without storing anything.
Sinks are the only places where results are kept (RAM) or written (Save).
"""
from .graph import Graph, GraphError, Link
from .note import NOTE_COLORS, Note
from .nodes import (DONE, ERROR, IDLE, MISSING, NODE_TYPES, RUNNING, STALE, CurrentFileNode, DataNode, ForEachNode,
                    GroupInputNode, GroupNode, GroupOutputNode, LoopOutputNode, Node, ProcessorNode, SinkNode, new_id,
                    node_from_dict)
