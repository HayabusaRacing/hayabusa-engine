import matplotlib
import numpy as np
import matplotlib.pyplot as plt
import random as rd
from matplotlib.widgets import Button
import trimesh
from scipy.spatial import ConvexHull
from collections import namedtuple

matplotlib.use('TkAgg')

RayPointInfo = namedtuple('RayInfo', ['i', 'j', 'face', 'ray', 't'])


def vector_length(v):
    return np.sqrt(np.sum(v ** 2))


class Ray:
    def __init__(self, o, d):
        self.o = o
        self.d = d

    def at_t(self, t):
        return self.o + t * self.d


class RayBundle:

    def __init__(self, width, height, depth, density, center=None):
        self.ray_point_infos = None
        self.text_obj = None
        self.width = width
        self.height = height
        self.depth = depth
        self.density = density

        self.center = center if center is not None else np.array([width / 2, height / 2, depth / 2])
        self.rays, self.ts = self._generate_surface_rays()

    def _generate_surface_rays(self):
        self.ray_point_infos = []
        PointInfo = namedtuple('PointInfo', ['i', 'j', 'face', 'point'])
        point_infos = []
        for i in range(self.density + 1):
            u = i / self.density
            for j in range(self.density + 1):
                v = j / self.density

                w, h, d = self.width, self.height, self.depth

                point_infos.append(PointInfo(i=i, j=j, face='bottom', point=[w * u, h * v, 0]))  # bottom
                point_infos.append(PointInfo(i=i, j=j, face='top', point=[w * u, h * v, d]))  # top
                point_infos.append(PointInfo(i=i, j=j, face='front', point=[w * u, 0, d * v]))  # front
                point_infos.append(PointInfo(i=i, j=j, face='back', point=[w * u, h, d * v]))  # back
                point_infos.append(PointInfo(i=i, j=j, face='left', point=[0, h * u, d * v]))  # left
                point_infos.append(PointInfo(i=i, j=j, face='right', point=[w, h * u, d * v]))  # right
        rays = []
        ts = []
        for point_info in point_infos:
            length = vector_length(point_info.point - self.center)
            ts.append(length)
            unit_ray_vector = (point_info.point - self.center) / length
            ray = Ray(self.center, unit_ray_vector)
            rays.append(ray)
            self.ray_point_infos.append(RayPointInfo(i=point_info.i, j=point_info.j, face=point_info.face, ray=ray, t=length))
        return np.array(rays), np.array(ts)

    def set_ts(self, ts):
        self.ts = ts

    def get_points(self):
        points = []
        for i, ray in enumerate(self.rays):
            points.append(ray.at_t(self.ts[i]))
        return np.array(points)

    def randomize_ts(self, rand_factor):
        new_ts = np.zeros_like(self.ts)
        for i, t in enumerate(self.ts):
            new_t = t + (rd.random() * rand_factor) - rand_factor / 2
            new_ts[i] = max(0, new_t)
        self.ts = new_ts

    def visualize(self, scale=1.0):
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        points = self.get_points()

        xs, ys, zs = points[:, 0], points[:, 1], points[:, 2]
        ax.scatter(xs, ys, zs, c='b', s=5)

        cx, cy, cz = self.center
        ax.scatter([cx], [cy], [cz], c='k', s=50, label="Center")

        for i, ray in enumerate(self.rays):
            target = ray.at_t(self.ts[i])
            ax.plot(
                [cx, target[0]],
                [cy, target[1]],
                [cz, target[2]],
                color='r', linewidth=0.5
            )

        ax_button = plt.axes([0.8, 0.01, 0.1, 0.05])
        button = Button(ax_button, 'Replot')

        ts_str = np.array2string(np.array(self.ts), precision=2, threshold=10)
        self.text_obj = ax.text2D(0.05, 0.05, ts_str, transform=ax.transAxes, fontsize=8, color='green')

        button.on_clicked(lambda event: self._on_button_click(ax, fig))

        ax.legend()
        plt.show()

    def _on_button_click(self, ax, fig):
        self.randomize_ts(2)

        ax.clear()
        fig.canvas.flush_events()

        cx, cy, cz = self.center
        points = self.get_points()

        xs, ys, zs = points[:, 0], points[:, 1], points[:, 2]
        ax.scatter(xs, ys, zs, c='b', s=5)
        ax.scatter([cx], [cy], [cz], c='k', s=50, label="Center")

        for i, ray in enumerate(self.rays):
            target = ray.at_t(self.ts[i])
            ax.plot([cx, target[0]], [cy, target[1]], [cz, target[2]], color='r', linewidth=0.5)

        ts_str = np.array2string(np.array(self.ts), precision=2, threshold=10)
        self.text_obj = ax.text2D(0.05, 0.05, ts_str, transform=ax.transAxes, fontsize=8, color='green')
        ax.legend()

        print(points)

        fig.canvas.draw_idle()

    def export_stl(self, file_name):
        vertices = self.get_points()
        faces = self.build_faces()
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

        mesh.export(file_name)

    def build_faces(self):
        face_lookup = {}

        for idx, info in enumerate(self.ray_point_infos):
            face_lookup.setdefault(info.face, {})[(info.i, info.j)] = idx

        faces = []

        for face_name, grid, in face_lookup.items():
            for i in range(self.density):
                for j in range(self.density):
                    try:
                        a = grid[(i, j)]
                        b = grid[(i + 1, j)]
                        c = grid[(i, j + 1)]
                        d = grid[(i + 1, j + 1)]

                        faces.append([a, b, c])
                        faces.append([a, d, c])
                    except KeyError:
                        continue

        return np.array(faces)


if __name__ == "__main__":
    bundle = RayBundle(width=10, height=5, depth=7, density=1)
    bundle.visualize(scale=5.0)
    bundle.randomize_ts(3)
    bundle.export_stl("output.stl")
