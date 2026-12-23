"""Offline pyVis renderer shared by embedded viewing and HTML export."""

from __future__ import annotations

import html
import json
import textwrap
from importlib.resources import files
from pathlib import Path


def render_set_lineage(
    graph, *, focus_id="", dark=False, caption="Project set lineage", show_deleted=False
):
    import pyvis
    from jinja2 import FileSystemLoader
    from pyvis.network import Network

    background, foreground = ("#24262b", "#eeeeee") if dark else ("#fafafa", "#23262b")
    palette = {
        "source": "#88aebc",
        "operation": "#c7b7dc",
        "set": "#94bfa9",
        "assignment": "#d9ba86",
        "missing": "#d89494",
    }
    shapes = {
        "source": "database",
        "operation": "box",
        "set": "ellipse",
        "assignment": "hexagon",
        "missing": "box",
    }
    network = Network(
        height="100%",
        width="100%",
        directed=True,
        cdn_resources="in_line",
        bgcolor=background,
        font_color="#20242a",
    )
    for node in graph.nodes:
        label = textwrap.fill(node.label, width=32, max_lines=3, placeholder="…")
        deleted = node.details.get("deleted", False)
        if deleted:
            label += "\n[deleted]"
        elif node.details.get("historical"):
            label += "\n[historical revision]"
        if node.count is not None:
            label += f"\n{node.count:,} neurons"
        network.add_node(
            node.id,
            label=label,
            shape=shapes[node.kind],
            color="#adb2b9" if deleted else palette[node.kind],
            title=html.escape(
                f"{node.label} · {node.status}" + (" · deleted" if deleted else "")
            ),
            fullName=node.label,
            kind=node.kind,
            details=node.details,
            count=node.count,
            status=node.status,
            font={"color": "#20242a", "size": 15},
            margin=14,
        )
    for index, edge in enumerate(graph.edges):
        network.add_edge(
            edge.source,
            edge.target,
            id=f"edge:{index}",
            label=edge.label,
            dashes=edge.role == "criterion",
            role=edge.role,
            arrows="to",
            color="#b65757" if edge.negated else "#87919b",
            font={"size": 11, "color": foreground, "strokeWidth": 0},
        )
    network.set_options(
        json.dumps(
            {
                "layout": {
                    "hierarchical": {
                        "enabled": True,
                        "direction": "LR",
                        "sortMethod": "directed",
                        "levelSeparation": 290,
                        "nodeSpacing": 130,
                        "treeSpacing": 190,
                    }
                },
                "physics": {"enabled": False},
                "interaction": {"hover": True, "navigationButtons": False},
                "edges": {
                    "smooth": {
                        "type": "cubicBezier",
                        "forceDirection": "horizontal",
                        "roundness": 0.4,
                    }
                },
            }
        )
    )
    template_root = files("napari_neuron_navigator").joinpath("templates")
    resources = Path(pyvis.__file__).parent / "templates" / "lib" / "vis-9.1.2"
    network.templateEnv.loader = FileSystemLoader(str(template_root))
    network.path = "set_lineage.html"
    network.templateEnv.globals.update(
        vis_script=(resources / "vis-network.min.js").read_text(encoding="utf-8"),
        vis_style=(resources / "vis-network.css").read_text(encoding="utf-8"),
        focus_id=focus_id,
        caption=caption,
        background=background,
        foreground=foreground,
        current_node_ids=[n.id for n in graph.without_deleted_sets().nodes],
        show_deleted=show_deleted,
    )
    return network.generate_html()
