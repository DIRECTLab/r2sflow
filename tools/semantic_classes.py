"""Coarse navigation classes for the hospital sim, from the scene's object names.

The hospital USD carries no semantic schema, so each object (a direct child of the
scene root, e.g. /Root/SM_HospitalBed_02d8) is classed by its name with trailing copy
numbers stripped (SM_HospitalBed_02d). Rules are tried in order; the first match wins.

    0 ignore        no return, or a return too far from any scene surface; not scored
    1 floor
    2 wall          walls, trims, ceilings / roofs, stairs, ceiling lights
    3 door/window
    4 furniture     beds, desks, shelves, cabinets, carts, toilets, machines
    5 small object  chairs, wheelchairs, bins, computers, boxes, wall-mounted fixtures
    6 other         anything that matches no rule
    7 person        animated characters (lidargen --people); found by label_grid_scans.py
                    from the logged character positions, not from object names

Label files store these raw ids. Each segmentation task maps them onto its own
classes through TASKS[task]["lut"]:
    nav    the 7 classes above; person -> ignore
    human  ignore / background / person
"""

from __future__ import annotations

import re

import numpy as np

CLASSES = ["ignore", "floor", "wall", "door/window", "furniture", "small object", "other"]
IGNORE, OTHER, PERSON = 0, 6, 7
RAW_CLASSES = CLASSES + ["person"]
# RGB per class for figures and RViz.
COLORS = np.array([
    [0, 0, 0],        # ignore
    [140, 140, 140],  # floor
    [70, 130, 180],   # wall
    [250, 170, 30],   # door/window
    [220, 20, 60],    # furniture
    [0, 200, 120],    # small object
    [180, 90, 200],   # other
], dtype=np.uint8)

# Segmentation tasks: class names, colours, and a lookup from raw label id to task class.
TASKS = {
    "nav": dict(classes=CLASSES, colors=COLORS,
                lut=np.array([0, 1, 2, 3, 4, 5, 6, IGNORE], np.uint8)),
    "human": dict(classes=["ignore", "background", "person"],
                  colors=np.array([[0, 0, 0], [150, 150, 150], [255, 40, 40]], np.uint8),
                  lut=np.array([0, 1, 1, 1, 1, 1, 1, 2], np.uint8)),
}

RULES = [
    (1, r"Floor|^GroundPlane$"),
    (3, r"^(SM_Door|Geo_M_DobleDoor|Geo_M_DoorFrame|GlassDoor|Geo_M_Window)$|^SM_Door_"),
    (2, r"Wall|Trim|Ceiling|Roof|Rooff|Stairs|^Geo_M_Light|^Light_test$"),
    (4, r"Bed|Gurney|Desk|Shelf|Cabinet|Cart|^SM_Toilet$|Washbasin|Pharmacy|SideTable|DrinksMachine|"
        r"WaterDispenser|Chart_Rack"),
    (5, r"Chair|TrashCan|trashcan|Computer|Book|Bottle|MedicalBag|MedicalBox|FirstAidKit|Container|"
        r"DisposalStand|^SM_Frame$|Intercom|Mirror|MopSet|Scale|SoapDispenser|ToiletPaper|Toolkit|"
        r"Toweldispenser|UtilitiesTray|WallMount|Xraylightbox|WarningSign|warningsign"),
]


def object_type(name: str) -> str:
    """Scene object name without its trailing copy numbers: SM_HospitalBed_02d8 -> SM_HospitalBed_02d."""
    return re.sub(r"(_?\d+)+$", "", name)


def class_of(name: str) -> int:
    t = object_type(name)
    for cls, pattern in RULES:
        if re.search(pattern, t):
            return cls
    return OTHER
