"""Track temporary occupied cells from time-aligned planar LiDAR scans."""

import math

import numpy as np

from .planning import StaticGrid, _segment_box_distance_squared


class DynamicObstacles:
    def __init__(self, grid, lidar):
        self.base = grid
        self.lidar = lidar
        self.grid = grid
        self.occupied = frozenset()
        self.sample_time = None
        self.has_observation = False
        self._clear_counts = {}
        self._angles = np.asarray(lidar.angles)
        # A small band around observed static surfaces absorbs scan alignment error.
        self._near_static = {
            (x + dx, y + dy)
            for x, y in grid.cells if grid.state((x, y)) == "occupied"
            for dx in (-1, 0, 1) for dy in (-1, 0, 1)
        }

    def update(self, sample, pose):
        if self.sample_time is not None and sample.sim_time <= self.sample_time:
            return
        self.sample_time = sample.sim_time
        ranges = np.asarray(sample.ranges, dtype=float)
        valid = (ranges >= self.lidar.blind_radius) & (ranges <= self.lidar.max_range)
        self.has_observation = bool(valid.any())
        if not valid.any():
            self._clear_counts.clear()
            return

        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        x, y = self.lidar.origin
        origin = np.array((pose.x + c*x - s*y, pose.y + s*x + c*y))
        angles = self._angles[valid] + pose.yaw
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        lengths = ranges[valid]
        resolution = self.base.resolution
        endpoints = np.floor((origin + directions * lengths[:, None]) / resolution).astype(int)
        hits = {tuple(cell) for cell in endpoints}
        new_hits = {cell for cell in hits if cell not in self._near_static and self.base.state(cell) == "free"}

        # Only clear cells before a real return, never beyond a return or through an occlusion.
        clearing = {}
        existing = tuple(self.occupied - hits)
        if existing:
            minimum = np.asarray(existing) * resolution - origin
            maximum = minimum + resolution
            with np.errstate(divide="ignore", invalid="ignore"):
                first = minimum[:, None, :] / directions
                last = maximum[:, None, :] / directions
            entry = np.maximum(np.minimum(first, last).max(axis=2), self.lidar.blind_radius)
            exit_ = np.minimum(np.maximum(first, last).min(axis=2), lengths - resolution / 2)
            traversed = (exit_ - entry > resolution / 4).any(axis=1)
            clearing = {cell: self._clear_counts.get(cell, 0) + 1
                        for cell, seen in zip(existing, traversed) if seen}
        cleared = {cell for cell, count in clearing.items() if count >= 2}
        self._clear_counts = {cell: count for cell, count in clearing.items() if cell not in cleared}
        occupied = (self.occupied | new_hits) - cleared
        if occupied != self.occupied:
            self.occupied = occupied
            # Leave a cell of planning clearance for tracking error and changing
            # views of a surface. Braking still checks the measured occupancy.
            buffered = {(x + dx, y + dy) for x, y in occupied
                        for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                        if self.base.state((x + dx, y + dy)) == "free"}
            self.grid = (StaticGrid(resolution, {**self.base.cells, **dict.fromkeys(buffered, 5.0)})
                         if buffered else self.base)

    def blocks_segment(self, start, end, radius):
        size = self.base.resolution
        for ix, iy in self.occupied:
            box = (ix * size, iy * size, (ix + 1) * size, (iy + 1) * size)
            if (box[0] > max(start[0], end[0]) + radius or box[2] < min(start[0], end[0]) - radius
                    or box[1] > max(start[1], end[1]) + radius or box[3] < min(start[1], end[1]) - radius):
                continue
            if _segment_box_distance_squared(start, end, box) <= radius**2:
                return True
        return False
