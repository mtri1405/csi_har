"""Recording labels and the supported training targets."""

import re

GROUPS = {
    "empty": "empty",
    "standing": "idle",
    "sitting": "idle",
    "laying": "idle",
    "walking": "movement",
    "jumping": "movement",
}
LEGACY_GROUPS = {"falling": "movement"}
TARGETS = ("group", "activity", "location", "presence")


def validate_labels(activity, location, *, allow_legacy=False):
    groups = GROUPS | LEGACY_GROUPS if allow_legacy else GROUPS
    if not isinstance(activity, str) or activity not in groups:
        raise ValueError("Chọn hoạt động hợp lệ.")
    if not isinstance(location, str) or (location and not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", location)):
        raise ValueError("Tên vùng phải dài tối đa 40 ký tự, dùng chữ thường, số, gạch ngang hoặc gạch dưới.")
    if activity == "empty" and location:
        raise ValueError("Để trống vùng vị trí cho phiên empty.")


def target_label(metadata, target):
    activity = metadata["label"]
    if target == "presence":
        return "empty" if activity == "empty" else "present"
    if target == "location":
        return metadata.get("location") or None
    return metadata["group"] if target == "group" else activity
