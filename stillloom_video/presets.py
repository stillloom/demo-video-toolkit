"""Editable shot recipes. Each preset expands to ordinary version-one project JSON."""


def starter_project(source: str, duration: float, preset: str = "fly-in") -> dict:
    if preset not in ("fly-in", "studio", "orbit", "clean"):
        raise ValueError(f"unknown preset {preset!r}")
    project = {"version": 1, "source": source, "canvas": {"width": 1280, "height": 720, "fps": 30},
               "zooms": [], "spotlights": []}
    if preset == "clean":
        project["canvas"].update(padding=0, radius=0)
    if preset in ("studio", "fly-in"):
        project["flyIn"] = {"duration": min(.85, duration), "from": "left"}
    if preset == "studio":
        project["canvas"].update(frame="browser", background=["#182736", "#697f83"], padding=.09)
    if preset == "orbit":
        project["canvas"].update(frame="device", background=["#202035", "#706a82"], padding=.1)
        project["poses"] = [{"at": 0, "yaw": -32, "pitch": 8, "scale": .86, "x": -.08},
                            {"at": .27 * duration},
                            {"at": .72 * duration},
                            {"at": duration, "yaw": 15, "scale": 1.04, "x": .035}]
    return project
