"""NovaFox GR00T recipes. RoboLab's arm reaches a commanded joint target ~3 control steps (0.20 s) later
(measured over 28 generated episodes), vs 0.14 s for MolmoSpaces (droid_molmo)."""
from positronic.vendors.gr00t.recipes import droid

droid_robolab = droid.override(action_lead_sec=0.2, binarize_grip=True)
