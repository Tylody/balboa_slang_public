# For 4.7 (make your own scene), runs with the 4.6 code.
# A blocky "Steve-style" figure lies in a blocky bed while a red blanket
# falls over his body.
#
# uv run python main.py 4_6 scenes/hw4/steve_bed.py
#
# All geometry is built from axis-aligned boxes (units: 1 "pixel" = 0.05).
# Steve lies on his back along the z axis, head toward +z, face up (+y).

import numpy as np
from scenes.hw4.geometry import make_cloth_grid, make_cloth_constraints

PX = 0.05

def rgb(r, g, b):
    return np.array([r, g, b], dtype=np.float32)

class MeshBuilder:
    # Collects boxes with flat normals and a color per vertex.
    def __init__(self):
        self.vertices, self.normals, self.colors, self.triangles = [], [], [], []
        # Applied to every box (in pixels); used to sink Steve into the bed
        self.offset = np.zeros(3, dtype=np.float32)

    def box(self, lo, hi, color):
        # lo, hi: (x, y, z) corners in pixels
        lo = (np.asarray(lo, dtype=np.float32) + self.offset) * PX
        hi = (np.asarray(hi, dtype=np.float32) + self.offset) * PX
        # (normal axis, sign)
        for axis in range(3):
            for sign in (-1, 1):
                u, v = [a for a in range(3) if a != axis]
                n = np.zeros(3, dtype=np.float32)
                n[axis] = sign
                corners = []
                for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = np.zeros(3, dtype=np.float32)
                    p[axis] = hi[axis] if sign > 0 else lo[axis]
                    p[u] = hi[u] if du else lo[u]
                    p[v] = hi[v] if dv else lo[v]
                    corners.append(p)
                base = len(self.vertices)
                for p in corners:
                    self.vertices.append(p)
                    self.normals.append(n)
                    self.colors.append(color)
                self.triangles.append((base, base + 1, base + 2))
                self.triangles.append((base, base + 2, base + 3))

    def build(self):
        return {
            'vertices': np.ascontiguousarray(self.vertices, dtype=np.float32),
            'triangles': np.ascontiguousarray(self.triangles, dtype=np.uint32),
            'vertex_normals': np.ascontiguousarray(self.normals, dtype=np.float32),
            'vertex_colors': np.ascontiguousarray(self.colors, dtype=np.float32),
        }

def build_collision_mesh():
    m = MeshBuilder()
    wood = rgb(0.45, 0.30, 0.16)
    mattress = rgb(0.92, 0.92, 0.90)
    pillow = rgb(0.98, 0.98, 0.98)

    # ---- Bed: mattress footprint x in [-10, 10], z in [-18, 18] ----
    # Solid base down to the floor (no legs / no gap under the bed).
    # A gap between the floor and the bed lets the cloth wedge in between
    # two contact planes with opposing normals, which makes it explode.
    m.box((-10, 0, -18), (10, 6, 18), wood)          # frame
    m.box((-10, 6, -18), (10, 9, 18), mattress)      # mattress, top at y = 9
    m.box((-10, 0, 18), (10, 16, 20), wood)          # headboard
    # (no footboard: a gap narrower than ~0.1 between it and Steve's feet would
    #  trap the cloth between two opposing contact planes)
    m.box((-7, 9, 10), (7, 11, 17), pillow)          # pillow, top at y = 11

    # ---- Steve, lying on his back (his height runs along +z) ----
    skin = rgb(0.80, 0.60, 0.46)
    hair = rgb(0.25, 0.15, 0.08)
    shirt = rgb(0.00, 0.62, 0.65)
    pants = rgb(0.25, 0.22, 0.60)
    shoe = rgb(0.45, 0.45, 0.45)
    white = rgb(1.0, 1.0, 1.0)
    iris = rgb(0.28, 0.20, 0.55)
    mouth = rgb(0.45, 0.25, 0.20)

    # Like the sleeping player in the game, Steve sinks into the bed:
    # his body overlaps the mattress and his head overlaps the pillow.
    SINK = 2  # pixels
    m.offset = np.array([0, -SINK, 0], dtype=np.float32)

    # head: z in [9, 17], sunk into the pillow (pillow top is y = 11)
    m.box((-4, 13, 9), (4, 19, 15), skin)            # face block
    m.box((-4, 13, 15), (4, 19, 17), hair)           # hair on top
    m.box((-4, 11, 9), (4, 13, 17), hair)            # hair on the back of the head
    # face details on the y = 19 surface
    for x0 in (-3, 1):
        m.box((x0, 19, 12), (x0 + 1, 19.3, 13), white)
        m.box((x0 + 1, 19, 12), (x0 + 2, 19.3, 13), iris)
    m.box((-1, 19, 10), (1, 19.3, 11), mouth)
    # torso: z in [-3, 9]
    m.box((-4, 9, -3), (4, 13, 9), shirt)
    # arms: sleeves (cyan) then hands (skin)
    for x0 in (-8, 4):
        m.box((x0, 9, 5), (x0 + 4, 13, 9), shirt)
        m.box((x0, 9, -3), (x0 + 4, 13, 5), skin)
    # legs: z in [-15, -3]
    for x0 in (-4, 0):
        m.box((x0, 9, -12), (x0 + 4, 13, -3), pants)
        m.box((x0, 9, -15), (x0 + 4, 13, -12), shoe)
    return m.build()

def make_scene():
    mesh = build_collision_mesh()

    # Red blanket: starts flat above Steve and falls onto him.
    # It covers from the chest down past the feet and hangs over the sides.
    nx, ny = 85, 62
    sx, sy = 1.7, 1.2
    positions, cloth_triangles, dx, dy = make_cloth_grid(nx, ny, sx, sy)
    positions[:, 1] = 1.4
    positions[:, 2] += -0.2
    edges, rest_lengths = make_cloth_constraints(nx, ny, dx, dy)
    inv_masses = np.ones(len(positions), dtype=np.float32)

    return {
        'positions': positions,
        'velocities': np.zeros_like(positions),
        'inv_masses': inv_masses,

        'constraint_edges': edges,
        'rest_lengths': rest_lengths,
        'triangles': cloth_triangles,
        'cloth_grid_width': nx,
        'cloth_grid_height': ny,
        'cloth_grid_size': (nx, ny),
        'spacing': (dx, dy),
        'cloth_color': (0.85, 0.08, 0.08),

        'collision_mesh': mesh,

        # Floor
        'planes': np.array([[0, 1, 0, 0]], dtype=np.float32),
        'spheres': np.zeros((0, 4), dtype=np.float32),

        'collision_distance': 0.015,
        'contact_margin': 0.04,
        'static_friction': 0.6,
        'kinetic_friction': 0.4,

        'substeps': 8,
        'iterations': 20,

        'cam_pos': (2.1, 1.8, -2.0),
        'cam_target': (0.0, 0.35, 0.0),
        'cam_up': (0.0, 1.0, 0.0),
    }
