"""Regression checks against deliberately authored, non-geometric normals."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from urdf_mujoco_converter import convert
from urdf_mujoco_converter._mesh import MeshExporter


@pytest.mark.parametrize("scale", [(1, 1, 1), (2, 3, 0.5), (-2, 3, 0.5)])
@pytest.mark.parametrize("triangle", [False, True])
def test_authored_normals_survive_instances_and_subdivision(
    tmp_path, scale, triangle
):
    mesh = (
        trimesh.Trimesh(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], process=False
        )
        if triangle
        else trimesh.creation.box()
    )
    # Unlike generated smooth/face normals, these cannot pass by recomputation.
    authored = np.column_stack(
        (
            np.linspace(0.1, 0.4, len(mesh.vertices)),
            mesh.vertices[:, 1],
            np.ones(len(mesh.vertices)),
        )
    )
    authored /= np.linalg.norm(authored, axis=1, keepdims=True)
    mesh.vertex_normals = authored
    scene = trimesh.Scene()
    transforms = []
    for index, angle in enumerate((0.0, 0.7)):
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("z", angle).as_matrix()
        transform[:3, 3] = [index * 3, 0.2, -0.4]
        transforms.append(np.diag([*scale, 1]) @ transform)
        if index == 0:
            scene.add_geometry(
                mesh, geom_name="shared", node_name="a", transform=transform
            )
        else:
            scene.graph.update(
                frame_to="b", matrix=transform, geometry="shared"
            )
    scene.export(tmp_path / "mesh.glb", include_normals=True)
    source = tmp_path / "robot.urdf"
    source.write_text(
        '<robot name="normals"><link name="base"><visual><geometry>'
        f'<mesh filename="mesh.glb" scale="{" ".join(map(str, scale))}"/>'
        "</geometry></visual></link></robot>"
    )
    result = convert(source, tmp_path / "out")
    model = mujoco.MjModel.from_xml_path(str(result.mjcf_path))
    entries = ET.parse(result.mjcf_path).findall(".//asset/mesh")
    assert len(entries) == 2
    for entry, matrix in zip(entries, transforms, strict=True):
        positions = mesh.vertices @ matrix[:3, :3].T + matrix[:3, 3]
        normals = authored @ np.linalg.inv(matrix[:3, :3])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        if triangle:
            # Independent expected midpoint interpolation after transforming
            # the endpoint normals, matching the exported surface subdivision.
            edges = np.array([[0, 1], [0, 2], [1, 2]])
            positions = np.vstack((positions, positions[edges].mean(axis=1)))
            midpoints = normals[edges].mean(axis=1)
            midpoints /= np.linalg.norm(midpoints, axis=1, keepdims=True)
            normals = np.vstack((normals, midpoints))
        # load_mesh flattens a Scene and can itself discard authored normals.
        exported = next(
            iter(
                trimesh.load_scene(
                    result.mjcf_path.parent / entry.get("file"), process=False
                ).geometry.values()
            )
        )
        distances, indices = cKDTree(positions).query(exported.vertices)
        assert distances.max() < 1e-7
        np.testing.assert_allclose(
            exported.vertex_normals, normals[indices], atol=2e-7
        )
        # The consuming compiler must preserve them too, after its internal
        # principal-axis frame change and vertex reindexing.
        mid = model.mesh(entry.get("name")).id
        fa, count = model.mesh_faceadr[mid], model.mesh_facenum[mid]
        vi = model.mesh_face[fa : fa + count].ravel() + model.mesh_vertadr[mid]
        ni = (
            model.mesh_facenormal[fa : fa + count].ravel()
            + model.mesh_normaladr[mid]
        )
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.mesh_quat[mid])
        rotation = rotation.reshape(3, 3)
        compiled = model.mesh_vert[vi] @ rotation.T + model.mesh_pos[mid]
        distances, indices = cKDTree(positions).query(compiled)
        assert distances.max() < 1e-6
        np.testing.assert_allclose(
            model.mesh_normal[ni] @ rotation.T, normals[indices], atol=2e-7
        )


def test_material_partition_preserves_authored_normals(tmp_path):
    mesh = trimesh.creation.box()
    normals = np.column_stack(
        (mesh.vertices[:, :2], np.ones(len(mesh.vertices)))
    )
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    mesh.vertex_normals = normals
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=mesh.vertices[:, :2],
        material=trimesh.visual.material.MultiMaterial(
            [
                trimesh.visual.material.PBRMaterial(metallicFactor=value)
                for value in (0.0, 1.0)
            ]
        ),
        face_materials=np.arange(len(mesh.faces)) % 2,
    )
    exporter = MeshExporter(
        tmp_path / "robot.urdf",
        tmp_path,
        tmp_path / "out",
        {},
        ET.Element("asset"),
        [],
        False,
    )
    parts = exporter._parts(mesh)
    assert len(parts) == 2
    for part in parts:
        distances, indices = cKDTree(mesh.vertices).query(part.vertices)
        assert distances.max() == 0
        np.testing.assert_allclose(part.vertex_normals, normals[indices])
        np.testing.assert_array_equal(part.visual.uv, mesh.visual.uv[indices])
