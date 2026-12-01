"""Project the fixed kitchen's red cup from native head RGB onto a calibrated plane."""
import numpy as np

from perception.red_cup import detect_red


def locate_red_cup(robot, observation, cup_height):
    rgb = observation.images["head"]
    red, green, blue = np.moveaxis(rgb, -1, 0)
    # Suppress the reddish wood grain visible behind the cup in this layout.
    saturated_red = (green < 0.4 * red) & (blue < 0.4 * red)
    detection = detect_red(np.where(saturated_red[..., None], rgb, 0))
    if detection is None:
        return None

    x, y, width, height = detection["bbox_xywh"]
    rows, columns = rgb.shape[:2]
    if width >= columns / 3 or height >= rows / 3:
        return None
    u, v = x + (width - 1) / 2, y + (height - 1) / 2

    camera_name = "d435i_camera_rgb"
    camera = robot.data.camera(camera_name)
    fovy = float(robot.model.camera(camera_name).fovy[0])
    focal = rows / (2 * np.tan(np.deg2rad(fovy / 2)))
    # MuJoCo optical coordinates use right, up, back. The supplied RGB has the
    # native camera orientation, with rows increasing downwards.
    ray = camera.xmat.reshape(3, 3) @ [(u - columns / 2) / focal, (rows / 2 - v) / focal, -1]
    if ray[2] >= -1e-6:
        return None
    distance = (cup_height - camera.xpos[2]) / ray[2]
    if not 0 < distance < 1.5:
        return None
    return camera.xpos + distance * ray
