"""Canvas items, one block kind per file. make_item() picks the item class for a node."""
from nims.framework.graph import model as M

from .data_item import DataItem
from .foreach_item import ForEachItem
from .group_item import GroupItem, GroupPortItem
from .link import DragLinkItem, LinkItem
from .loop_items import CurrentFileItem, LoopOutputItem
from .node_base import NodeItem
from .note_item import NoteItem
from .port import PortItem
from .processor_item import ProcessorItem
from .sink_item import SinkItem
from .style import PORT_R
from .viewer_item import ViewerItem


ITEM_FOR = {
    M.DataNode: DataItem, M.ProcessorNode: ProcessorItem, M.SinkNode: SinkItem,
    M.GroupNode: GroupItem, M.GroupInputNode: GroupPortItem, M.GroupOutputNode: GroupPortItem,
    M.ForEachNode: ForEachItem, M.CurrentFileNode: CurrentFileItem, M.LoopOutputNode: LoopOutputItem,
}


def make_item(node: M.Node) -> NodeItem:
    if isinstance(node, M.ProcessorNode) and node.is_view:
        return ViewerItem(node)
    return ITEM_FOR.get(type(node), NodeItem)(node)
