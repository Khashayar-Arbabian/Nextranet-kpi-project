"""Day 3: export the workflow definition (JSON) and draw its diagram (PNG)."""
import matplotlib                                                   # plotting library
matplotlib.use("Agg")                                               # draw into image files (no window)
import matplotlib.pyplot as plt                                     # the plotting functions
from matplotlib.patches import FancyBboxPatch                       # rounded boxes

from kpi import config as C, workflow as W                          # our config and workflow

spec = W.export_workflow(C.ROOT / "workflow" / "workflow.json")     # write the JSON export
print("exported", len(spec["nodes"]), "nodes and", len(spec["edges"]), "edges to workflow/workflow.json")   # confirmation

names = [n["id"] for n in spec["nodes"]]                            # the node names
fig, ax = plt.subplots(figsize=(13, 3.6))                           # one wide picture
pos = {n: (1.2 + 2.3 * i, 2.4) for i, n in enumerate(names[:-1])}   # the normal path in a row
pos["failure_alert"] = (pos["notify"][0] - 2.3, 0.6)                # the failure box below
for n, (x, y) in pos.items():                                       # draw every node
    ax.add_patch(FancyBboxPatch((x - 0.95, y - 0.4), 1.9, 0.8, boxstyle="round,pad=0.05",   # a rounded box for each node (failure node in red)
                                fc="#fde7e7" if n == "failure_alert" else "#e3eefa", ec="#1f4e79"))   # the box
    ax.text(x, y, n.replace("_", " "), ha="center", va="center", fontsize=10)   # its name
for e in spec["edges"]:                                             # draw every arrow
    (x1, y1), (x2, y2) = pos[e["from_"]], pos[e["to"]]              # from and to
    err = e.get("on") == "error"                                    # failure arrows are dashed red
    ax.annotate("", xy=(x2, y2 + 0.4) if err else (x2 - 0.95, y2), xytext=(x1, y1 - 0.4) if err else (x1 + 0.95, y1),   # an arrow for each edge (dashed red for failures)
                arrowprops=dict(arrowstyle="->", color="tab:red" if err else "#1f4e79", ls="--" if err else "-", lw=1))
ax.set_xlim(0, 13); ax.set_ylim(0, 3.4); ax.axis("off")             # tidy the picture
ax.set_title("Workflow: one run per new value (failures go to the failure alert)", fontsize=11)   # title
plt.tight_layout()                                                  # avoid overlapping labels
fig.savefig(C.FIGURES / "workflow.png", dpi=110)                    # save the diagram
