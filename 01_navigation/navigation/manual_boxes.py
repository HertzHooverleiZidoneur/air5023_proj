"""Ground placement and contact monitoring for the movable kitchen demo boxes."""

import math

from .scene_grid import _robot_colliders


class ManualBoxContact(RuntimeError):
    """A demo box came into physical contact with the moving robot."""


class ManualBoxes:
    def __init__(self, session):
        self.session = session
        self.boxes = {}
        if getattr(session, "obstacles", None) is None:
            return

        model = session.robot.model
        for names, label in (
                (("navigation_box_orange", "navigation_test_box"), "橙箱"),
                (("navigation_box_blue",), "蓝箱")):
            for name in names:
                try:
                    body, geom = model.body(name), model.geom(name)
                except KeyError:
                    continue
                mocap = int(body.mocapid[0])
                if mocap >= 0:
                    self.boxes[name] = (label, mocap, geom.id, tuple(map(float, geom.size)))
                    break
        if self.boxes:
            self.robot_geoms, _ = _robot_colliders(model)
            self.labels_by_geom = {geom: label for label, _, geom, _ in self.boxes.values()}

    def controls(self):
        return {name: box[0] for name, box in self.boxes.items()}

    def land(self, name):
        label, mocap, _, (half_width, half_depth, half_height) = self.boxes[name]
        data = self.session.robot.data
        pos = data.mocap_pos[mocap]
        xy = tuple(map(float, pos[:2]))
        radius = math.hypot(half_width, half_depth)
        if not self.session.grid.is_clear(xy, footprint_radius=radius, keepouts=self.session.keepouts):
            return f"请先把{label}水平拖到空闲的地面上方。"
        pose = self.session.pose
        if math.dist(xy, (pose.x, pose.y)) <= radius + self.session.radius:
            return f"{label}离底盘太近，请先拖远一点。"
        for _, other_id, _, (width, depth, height) in self.boxes.values():
            other = data.mocap_pos[other_id]
            if (other_id != mocap and abs(half_height + 0.001 - other[2]) < half_height + height
                    and math.dist(xy, other[:2]) <= radius + math.hypot(width, depth)):
                return f"{label}下方有另一个箱子，请先拉开距离。"
        pos[2] = half_height + 0.001
        data.mocap_quat[mocap] = (1.0, 0.0, 0.0, 0.0)
        return f"{label}已放到地面，导航将通过 LiDAR 更新障碍。"

    def check_contact(self):
        if not self.boxes:
            return
        for contact in self.session.robot.data.contact:
            if contact.efc_address < 0:
                continue
            first, second = contact.geom1, contact.geom2
            if second in self.robot_geoms:
                first, second = second, first
            if first in self.robot_geoms and second in self.labels_by_geom:
                self.session.stop()
                label = self.labels_by_geom[second]
                raise ManualBoxContact(f"机器人与{label}接触，已发出停车指令。请移开箱子后重新开始导航。")
