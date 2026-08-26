"""Human-readable labels for the feature vector, shared by the capture script
and the trainer so the classifier's reasoning can be explained in plain
language instead of just printing a class name.
"""

ANGLE_LABELS = {
    "THUMB MCP":  "Thumb base joint angle",
    "THUMB IP":   "Thumb tip joint angle",
    "INDEX MCP":  "Index base joint angle",
    "INDEX PIP":  "Index middle joint angle",
    "INDEX DIP":  "Index tip joint angle",
    "MIDDLE PIP": "Middle finger middle joint angle",
    "RING PIP":   "Ring finger middle joint angle",
    "PINKY PIP":  "Pinky middle joint angle",
}

VAR_LABELS = {
    "var1": "Thumb reach from wrist",
    "var2": "Index reach from wrist",
    "var3": "Ring reach from wrist",
    "var4": "Pinky reach from wrist",
    "var5": "Index-to-middle finger spread",
    "var6": "Middle-to-ring finger spread",
    "var7": "Ring-to-pinky finger spread",
}

# feature name (as it appears in FEATURE_NAMES / the CSV header) -> plain
# English description a non-technical reader can understand.
FEATURE_LABELS = {}
FEATURE_LABELS.update({f"ang_{n.replace(' ', '_')}": lbl for n, lbl in ANGLE_LABELS.items()})
FEATURE_LABELS.update({f"ratio_{k}": lbl for k, lbl in VAR_LABELS.items()})


def feature_label(name):
    return FEATURE_LABELS.get(name, name)


def feature_unit(name):
    return "°" if name.startswith("ang_") else ""
