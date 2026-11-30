"""Select reachable base poses for a side-grasp at a tabletop."""

import math

from .planning import plan_route
from .tracking import Pose


def select_grasp_goals(target, table_bounds, current, grid, *, footprint_radius,
                       grasp_reachable, keepouts=()):
    """Rank static-map routes to base poses whose right side faces the target."""
    x, y, z = target
    xmin, ymin, xmax, ymax = table_bounds
    if not all(map(math.isfinite, (x, y, z, xmin, ymin, xmax, ymax))):
        raise ValueError("Target and table bounds must be finite")
    if xmin >= xmax or ymin >= ymax:
        raise ValueError("Table bounds must describe a nonempty rectangle")
    if not (xmin <= x <= xmax and ymin <= y <= ymax):
        raise ValueError("The grasp target must be over its configured tabletop")

    clearance = dict(footprint_radius=footprint_radius, keepouts=keepouts)
    start = (current.x, current.y)
    candidates = []
    for nx, ny, edge, yaw in ((0, 1, ymax-y, 0.0), (0, -1, y-ymin, math.pi),
                              (1, 0, xmax-x, math.pi/2), (-1, 0, x-xmin, -math.pi/2)):
        nearest = edge + footprint_radius + grid.resolution
        for standoff in sorted({max(nearest, distance) for distance in (0.78, 0.81, 0.85, 0.90)}):
            point = x + nx * standoff, y + ny * standoff
            if grid.is_clear(point, **clearance):
                candidates.append((math.dist(start, point), Pose(*point, yaw)))

    ranked = []
    for _, goal in sorted(candidates, key=lambda candidate: candidate[0]):
        if not grasp_reachable(goal):
            continue
        endpoint = (goal.x, goal.y)
        route = plan_route(grid, start, endpoint, goal_yaw=goal.yaw, **clearance)
        if route is not None:
            length = sum(math.dist(a, b) for a, b in zip(route.waypoints, route.waypoints[1:]))
            extra_space = grid.is_clear(endpoint, footprint_radius=footprint_radius + grid.resolution,
                                        keepouts=keepouts)
            ranked.append((length, not extra_space, goal))
    return tuple(goal for _, _, goal in sorted(ranked, key=lambda item: item[:2]))
