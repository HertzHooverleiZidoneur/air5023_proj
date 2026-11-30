"""Plan and follow grid routes through the Stretch RobotInterface."""

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
import math

from .docking import station_depth
from .dynamic_obstacles import DynamicObstacles
from .planning import plan_route
from .scene_grid import SceneGrid, build_scene_grid, robot_radius
from .tracking import DEFAULT_CRUISE_SPEED, Pose, Route, RouteTracker


LIVE_CLEARANCE_MARGIN = 0.025


class GridNavigationError(RuntimeError):
    """The planned or commanded movement has insufficient clearance."""


class NavigationUnreachable(GridNavigationError):
    """No requested goal is reachable on the fixed grid."""


class NavigationBlocked(TimeoutError):
    """No usable route opened before the navigation deadline."""


class _RouteBlocked(GridNavigationError):
    """A live obstacle interrupted a route or station approach."""


@dataclass(frozen=True)
class Visit:
    goal: Pose
    pose: Pose
    path: tuple[tuple[float, float], ...]
    sim_time: float


class GridNavigationSession:
    """Own navigation commands and pose feedback for one continuous simulator run."""

    def __init__(self, robot, navigation_grid, *, pose_source=None, keepouts=(),
                 radius=None, slam=None, cruise_speed=DEFAULT_CRUISE_SPEED, dynamic=False):
        self.robot = robot
        self.grid = navigation_grid
        self.keepouts = tuple(keepouts)
        self.radius = robot_radius(robot.model, robot.data) if radius is None else radius
        self.slam = slam
        self.cruise_speed = cruise_speed
        if dynamic and (slam is None or pose_source is not None):
            raise ValueError("Dynamic navigation requires pose and LiDAR from the same Stretch SLAM instance")
        self.obstacles = DynamicObstacles(navigation_grid, slam.sensors.lidar) if dynamic else None
        self.navigation_events = []
        self._linear_speed = 0.0
        self._read_pose = pose_source or (slam.read_pose if slam else lambda: _read_pose(robot))
        self.pose = self._read_pose()

    def tick(self):
        previous = self.slam.latest_sample if self.obstacles else None
        self.robot.step()
        self.pose = self._read_pose()
        if self.obstacles:
            sample = self.slam.latest_sample
            dt = sample.sim_time - previous.sim_time
            if dt > 0:
                wheel_travel = sum(b - a for a, b in zip(previous.wheel_pos, sample.wheel_pos))
                self._linear_speed = self.slam.sensors.wheel_radius * wheel_travel / (2 * dt)
            self.obstacles.update(sample, self.pose)
        return self.pose

    def stop(self):
        self.robot.move_base(0.0, 0.0)
        self.robot.server.push_command(self.robot.command)

    def go(self, goal, *, station=None, timeout=240, cancelled=lambda: False,
           on_plan=lambda route: None, on_update=lambda pose, phase: None, alternatives=()):
        """Plan and follow a goal. A cancelled job settles and returns None."""
        try:
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("Navigation timeout must be positive and finite")
            deadline = self.robot.data.time + timeout
            if self.obstacles:
                return self._go_dynamic(goal, alternatives, station, deadline, cancelled, on_plan, on_update)
            if alternatives:
                raise ValueError("Alternative goals require dynamic navigation")
            return self._go(goal, deadline, station, cancelled, on_plan, on_update)
        finally:
            self.stop()

    def _go(self, goal, deadline, station=None, cancelled=lambda: False,
            on_plan=lambda route: None, on_update=lambda pose, phase: None):
        if station is not None:
            if station.pose != goal:
                raise ValueError("Station pose must match its goal")
            if not station.uses_lidar_docking:
                station = None
            elif self.slam is None:
                raise ValueError("LiDAR docking requires Stretch SLAM")
        approach = goal if station is None else station.approach
        start = self.pose
        if station is not None:
            remaining, lateral, heading = station.offsets(start)
            if (-0.05 <= remaining <= station.approach_distance and abs(lateral) <= 0.04
                    and abs(heading) <= 0.12):
                approach = start
        route = plan_route(self.grid, (start.x, start.y), (approach.x, approach.y),
                           footprint_radius=self.radius + 0.05, goal_yaw=approach.yaw,
                           keepouts=self.keepouts)
        if route is None:
            raise GridNavigationError(f"No clear path to goal ({goal.x:g}, {goal.y:g})")
        points = route.waypoints
        if station is not None:
            terminal = (goal.x, goal.y)
            if not self.grid.is_segment_clear(points[-1], terminal,
                                              footprint_radius=self.radius + 0.05,
                                              keepouts=self.keepouts):
                raise GridNavigationError("Station approach lacks clearance")
            points = (*points, terminal)
        on_plan(Route(points, goal.yaw))
        if station is None or approach != start:
            self._follow(route, deadline, cancelled, on_update)
        if station is not None and not cancelled():
            self._dock(station, deadline, cancelled, on_update)
        if cancelled():
            self._settle(on_update, "cancelling")
            return None
        return Visit(goal, self.pose, points, float(self.robot.data.time))

    def _record(self, event, **details):
        self.navigation_events.append({"event": event, "sim_time": float(self.robot.data.time), **details})

    def _plan_dynamic(self, start, goals, station, grid):
        """Search immutable maps and poses. This method runs outside the simulator loop."""
        start_xy = (start.x, start.y)
        clearance = dict(footprint_radius=self.radius + 0.05, keepouts=self.keepouts)
        attempts = []
        for goal in goals:
            approach = station.approach if station else goal
            route = plan_route(grid, start_xy, (approach.x, approach.y),
                               goal_yaw=approach.yaw, **clearance)
            if route is not None and station is not None:
                if not grid.is_segment_clear(route.waypoints[-1], (goal.x, goal.y), **clearance):
                    route = None
            attempts.append({"goal": (goal.x, goal.y, goal.yaw), "route_found": route is not None})
            if route is not None:
                return (goal, route), attempts, True
        # Static reachability distinguishes a temporary obstruction from an unreachable request.
        reachable = grid is not self.grid and self._plan_dynamic(start, goals, station, self.grid)[0] is not None
        return None, attempts, reachable

    def _go_dynamic(self, goal, alternatives, station, deadline, cancelled, on_plan, on_update):
        if station is not None and station.pose != goal:
            raise ValueError("Station pose must match its goal")
        station = station if station and station.uses_lidar_docking else None
        if station is not None and alternatives:
            raise ValueError("Supply alternatives as pose goals without LiDAR station docking")
        goals = tuple(dict.fromkeys((goal, *alternatives)))
        self.navigation_events.clear()
        self.pose = self._read_pose()
        self.obstacles.update(self.slam.latest_sample, self.pose)
        self.stop()
        worker = ThreadPoolExecutor(max_workers=1)
        blocked = False
        try:
            while not cancelled() and self.robot.data.time < deadline:
                if not self.obstacles.has_observation:
                    blocked = True
                    on_update(self.tick(), "waiting_for_scan")
                    continue
                snapshot = self.obstacles.grid
                occupied = self.obstacles.occupied
                self._record("planning")
                future = worker.submit(self._plan_dynamic, self.pose, goals, station, snapshot)
                while not cancelled() and self.robot.data.time < deadline:
                    if wait((future,), timeout=1 / self.robot.control_hz).done:
                        break
                    on_update(self.tick(), "planning")
                if cancelled() or self.robot.data.time >= deadline:
                    break
                plan, attempts, reachable = future.result()
                self._record("plan_result", attempts=attempts)
                if not reachable:
                    raise NavigationUnreachable("No goal is reachable on the fixed navigation grid")
                if plan is None:
                    blocked = True
                    self._record("waiting_for_clearance")
                    while (not cancelled() and self.robot.data.time < deadline
                           and not occupied - self.obstacles.occupied):
                        on_update(self.tick(), "waiting_for_clearance")
                    continue

                selected, route = plan
                points = (*route.waypoints, (selected.x, selected.y)) if station else route.waypoints
                if not self._live_route_clear(points[1:] or points, self.radius + 0.05, check_entry=True):
                    blocked = True
                    continue
                blocked = False
                on_plan(Route(points, selected.yaw))
                tracker = self._tracker(route)
                tracking_done = False
                while not cancelled() and self.robot.data.time < deadline:
                    try:
                        if not tracking_done:
                            self._follow(route, deadline, cancelled, on_update, tracker=tracker)
                            tracking_done = True
                        if station is not None and not cancelled():
                            self._dock(station, deadline, cancelled, on_update)
                        if not cancelled() and self.robot.data.time < deadline:
                            return Visit(selected, self.pose, points, float(self.robot.data.time))
                        break
                    except _RouteBlocked as error:
                        blocked = True
                        self._record("braking", reason=str(error),
                                     pose=(self.pose.x, self.pose.y, self.pose.yaw))
                        self._settle(on_update, "braking")
                        self._record("stopped")
                        resume_by = min(deadline, self.robot.data.time + 1.25)
                        remaining = () if tracking_done else tracker.remaining_waypoints
                        if station is not None:
                            remaining = (*remaining, (selected.x, selected.y))
                        while not cancelled() and self.robot.data.time < resume_by:
                            if self._live_route_clear(remaining, self.radius + LIVE_CLEARANCE_MARGIN,
                                                      check_entry=True):
                                self._record("resuming_route")
                                blocked = False
                                break
                            on_update(self.tick(), "checking_original_route")
                        if blocked:
                            # Prefer the current target even after an earlier switch to a backup.
                            goals = (selected, *(other for other in goals if other != selected))
                            break
            if cancelled():
                self._settle(on_update, "cancelling")
                return None
            if blocked:
                raise NavigationBlocked("Navigation timed out waiting for a usable route")
            raise TimeoutError("Grid navigation exceeded its simulation-time budget")
        finally:
            worker.shutdown(wait=False, cancel_futures=True)

    def _live_route_clear(self, points, radius, *, check_entry=False):
        path = ((self.pose.x, self.pose.y), *points)
        if check_entry and not self.grid.is_segment_clear(
                path[0], path[1], footprint_radius=radius, keepouts=self.keepouts):
            return False
        return self.obstacles.has_observation and all(
            not self.obstacles.blocks_segment(a, b, radius) for a, b in zip(path, path[1:])
        )

    def _tracker(self, route):
        robot = self.robot
        return RouteTracker(route, max_vx=robot.base_limits[0], max_wz=robot.base_limits[1],
                            cruise_speed=self.cruise_speed)

    def _follow(self, route, deadline, cancelled, on_update, *, tracker=None):
        tracker = tracker or self._tracker(route)
        checked = frozenset()
        while not cancelled() and self.robot.data.time < deadline:
            command = tracker.update(self.pose)
            occupied = self.obstacles.occupied if self.obstacles else frozenset()
            if occupied - checked:
                # A* leaves a larger margin than the running clearance test so
                # a tracking correction within that margin cannot restart A*.
                if not self._live_route_clear(tracker.remaining_waypoints, self.radius + LIVE_CLEARANCE_MARGIN):
                    self.stop()
                    raise _RouteBlocked("Temporary obstacle blocks the remaining route")
            checked = occupied
            if command.reached:
                self._settle(on_update, "settling")
                if tracker.update(self.pose).reached:
                    return
                continue
            self._move(command.vx, command.wz, on_update, command.phase)
        if not cancelled():
            raise TimeoutError("Grid navigation exceeded its simulation-time budget")

    def _dock(self, station, deadline, cancelled, on_update):
        lidar = self.slam.sensors.lidar
        goal = station.pose
        c, s = math.cos(goal.yaw), math.sin(goal.yaw)
        missing = 0
        while not cancelled() and self.robot.data.time < deadline:
            remaining, lateral, heading = station.offsets(self.pose)
            depth = station_depth(station, self.pose, lidar, self.slam.latest_sample)
            if depth is None:
                self.stop()
                on_update(self.tick(), "acquiring station plane")
                missing += 1
                if missing >= math.ceil(0.5 * self.robot.control_hz):
                    raise GridNavigationError("No reliable LiDAR station plane")
                continue
            missing = 0
            corrected = Pose(self.pose.x + (remaining - depth) * c,
                             self.pose.y + (remaining - depth) * s, self.pose.yaw)
            if abs(depth) <= 0.018 and abs(lateral) <= 0.04 and abs(heading) <= 0.04:
                self._settle(on_update, "settling")
                stopped_depth = station_depth(station, self.pose, lidar, self.slam.latest_sample)
                _, stopped_lateral, stopped_heading = station.offsets(self.pose)
                if (stopped_depth is not None and abs(stopped_depth) <= 0.023
                        and abs(stopped_lateral) <= 0.04 and abs(stopped_heading) <= 0.04):
                    return
                continue
            vx = max(-0.04, min(0.085, depth * 0.75)) if abs(depth) > 0.018 else 0.0
            cross_track = math.atan2(lateral, 0.35) if vx > 0 else 0.0
            wz = max(-0.35, min(0.35, -1.8 * (heading + cross_track)))
            self._move(vx, wz, on_update, "docking", corrected=corrected)
        if not cancelled():
            raise TimeoutError("Station docking exceeded its simulation-time budget")

    def _move(self, vx, wz, on_update, phase, *, corrected=None):
        robot = self.robot
        dt = 1 / robot.control_hz
        distance = vx * dt
        radius = self.radius + 0.02 + abs(distance * wz * dt) / 2
        if self.obstacles:
            # Wheel feedback covers residual motion when the next command slows or turns in place.
            velocity = max((self._linear_speed, vx), key=abs)
            stopping = velocity * (dt + abs(velocity) / (2 * 0.45))
            x, y, yaw = self.pose.x, self.pose.y, self.pose.yaw
            ahead = (x + stopping * math.cos(yaw), y + stopping * math.sin(yaw))
            margin = abs(stopping * wz) * (dt + abs(velocity) / 0.45) / 2
            if not self.obstacles.has_observation or self.obstacles.blocks_segment(
                    (x, y), ahead, self.radius + LIVE_CLEARANCE_MARGIN + margin):
                self.stop()
                raise _RouteBlocked("Temporary obstacle blocks braking clearance")
        check_poses = (self.pose,) if corrected is None else (self.pose, corrected)
        for pose in check_poses:
            start = (pose.x, pose.y)
            end = (pose.x + distance * math.cos(pose.yaw),
                   pose.y + distance * math.sin(pose.yaw))
            if not self.grid.is_segment_clear(start, end, footprint_radius=radius,
                                              keepouts=self.keepouts):
                raise GridNavigationError("Tracking stopped because the next movement lacks clearance")
        robot.move_base(vx, wz)
        on_update(self.tick(), phase)

    def _settle(self, on_update, phase):
        self.stop()
        quiet = 0
        hz = self.robot.control_hz
        previous = self.slam.latest_sample if self.slam else None
        for tick in range(math.ceil(2 * hz)):
            on_update(self.tick(), phase)
            if self.slam is None:
                quiet = 3
            else:
                sample = self.slam.latest_sample
                dt = sample.sim_time - previous.sim_time
                wheel_speed = max(abs(a - b) for a, b in zip(sample.wheel_pos, previous.wheel_pos))
                still = (wheel_speed * self.slam.sensors.wheel_radius < 0.015 * dt
                         and abs(sample.gyro_z) < 0.04)
                quiet = quiet + 1 if still else 0
                previous = sample
            if tick + 1 >= math.ceil(0.3 * hz) and quiet >= 3:
                return
        raise GridNavigationError("The base did not settle after a zero-velocity command")


def navigate_grid(robot, waypoints, timeout=150, *, on_arrival=None, pose_source=None,
                  navigation_grid=None, slam=None, dynamic=False):
    """Visit world-frame goals using one pose source and an optional live obstacle layer."""
    try:
        goals = tuple(Pose(*map(float, waypoint)) for waypoint in waypoints)
        if any(not all(math.isfinite(v) for v in (goal.x, goal.y, goal.yaw)) for goal in goals):
            raise ValueError("Waypoints must contain finite world x,y,yaw")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Navigation timeout must be positive and finite")
        if not goals:
            return []

        if dynamic and navigation_grid is None:
            raise ValueError("Dynamic navigation requires a fixed reference map")
        read_pose = pose_source or (slam.read_pose if slam else lambda: _read_pose(robot))
        start = read_pose()
        if navigation_grid is None:
            points = [(point.x, point.y) for point in (start, *goals)]
            scene = build_scene_grid(robot.model, robot.data, points)
        else:
            scene = SceneGrid(navigation_grid, robot_radius(robot.model, robot.data))
        deadline = robot.data.time + timeout
        session = GridNavigationSession(robot, scene.grid, pose_source=pose_source,
                                        radius=scene.robot_radius, slam=slam, dynamic=dynamic)
        visits = []
        for goal in goals:
            if robot.data.time >= deadline:
                raise TimeoutError("Grid navigation exceeded its simulation-time budget")
            session.pose = read_pose()
            visit = (session.go(goal, timeout=deadline - robot.data.time) if dynamic
                     else session._go(goal, deadline))
            visits.append(visit)
            if on_arrival is not None:
                on_arrival(visit)
        return visits
    finally:
        robot.move_base(0.0, 0.0)
        robot.server.push_command(robot.command)


def _read_pose(robot):
    return Pose(*map(float, robot.get_state()["base_pose"]))
