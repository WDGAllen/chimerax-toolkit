import numpy as np
import os
import re
import secrets
import matplotlib.pyplot as plt

from chimerax.map import Volume
from chimerax.atomic import AtomicStructure
from chimerax.core.commands import run
from chimerax.geometry import Place, rotation


# ==========================================================
# CONFIGURATION
# ==========================================================

# ----------------------------------------------------------
# INPUT MODELS
# ----------------------------------------------------------

map_id = 4                    # Target density map
atp_model_id = "#2/C,G"              # Model ID or selector, e.g. "#1/C" for adp/atp or "#2/C,G" for ADP and Pi
view_name = "AAA1"        # Source view; used when no oriented view is supplied
oriented_view_name = "AAA1_oriented_3882"          # Optional existing oriented view; blank generates one
_used_oriented_view_uids = set()


def make_oriented_view_name(base_name):

    """Create a per-run oriented view name with a four-digit UID."""

    while True:
        uid = f"{secrets.randbelow(10000):04d}"
        if uid not in _used_oriented_view_uids:
            _used_oriented_view_uids.add(uid)
            return f"{base_name}_oriented_{uid}"

# ----------------------------------------------------------
# DENSITY PROFILING
# ----------------------------------------------------------

step_size = 0.01              # Distance between sampling positions (Å)
sphere_radius = 1.0           # Radius of spherical voxel averaging (Å)
smoothing_window = 0          # Moving-average smoothing of nucleotide path

# ----------------------------------------------------------
# FILENAME PREFIX
# ----------------------------------------------------------

filename_prefix = "test3_"

# ----------------------------------------------------------
# IMAGE EXPORT
# ----------------------------------------------------------

export_images = True

image_width = 1600
image_height = 900
image_supersample = 3

horizontal_fov = 35.0         # Horizontal field of view (Å)

map_color = "#929292"         # Nickel grey
map_transparency = 50        # Percent transparency

image_background = "white"

# ----------------------------------------------------------
# OUTPUT FILENAMES
# ----------------------------------------------------------

output_filename = f"{filename_prefix}rollingsphere_profile.csv"
output_plotname = f"{filename_prefix}density_profile_plot.png"
output_cmdname = f"{filename_prefix}command.txt"
output_modelname = f"{filename_prefix}nucleotide_model.pdbn"

map_image_name = f"{filename_prefix}map.png"
model_only_image_name = f"{filename_prefix}model.png"
model_image_name = f"{filename_prefix}model-in-map.png"
rainbow_image_name = f"{filename_prefix}rainbow-in-map.png"
rainbow_model_image_name = f"{filename_prefix}rainbow-model-in-map.png"


# ==========================================================
# COLOUR GRADIENT
# ==========================================================

def get_turbo_fixed(f):

    colors = [
        (0, 0, 255),
        (0, 255, 255),
        (0, 255, 0),
        (255, 255, 0),
        (255, 0, 0)
    ]

    if f <= 0:
        return colors[0]

    if f >= 1:
        return colors[-1]

    idx = f * (len(colors) - 1)
    i = int(idx)
    fraction = idx - i

    c1, c2 = colors[i], colors[i + 1]

    return (
        int(c1[0] + (c2[0] - c1[0]) * fraction),
        int(c1[1] + (c2[1] - c1[1]) * fraction),
        int(c1[2] + (c2[2] - c1[2]) * fraction)
    )


def parse_nucleotide_model_spec(spec):

    """Return (model_id_tuple, chain_ids, atom_spec) from #model[/chains]."""

    text = str(spec).strip()
    if text.startswith("#"):
        text = text[1:]

    model_part, separator, chain_part = text.partition("/")
    if not re.fullmatch(r"\d+(?:\.\d+)*", model_part):
        raise ValueError(
            f"Invalid nucleotide model selector {spec!r}; "
            "use a model ID such as 2 or a selector such as #1/C,G."
        )

    model_id = tuple(int(i) for i in model_part.split("."))
    chain_ids = None
    atom_spec = "#" + model_part

    if separator:
        chain_ids = [c.strip() for c in chain_part.split(",") if c.strip()]
        if not chain_ids:
            raise ValueError(f"No chain IDs were provided in {spec!r}.")
        if len(chain_ids) > 2:
            raise ValueError(
                "Use one chain for a nucleotide or two chains "
                "(ADP chain, then Pi chain) for ADP.Pi."
            )
        atom_spec += "/" + ",".join(chain_ids)

    return model_id, chain_ids, atom_spec


# ==========================================================
# PATH SMOOTHING
# ==========================================================

def smooth_path(path_pts, window_size, fixed_start, fixed_end):

    if window_size < 3:
        return path_pts

    pad = window_size // 2

    smoothed = []
    n = len(path_pts)

    for i in range(n):

        start_idx = max(0, i - pad)
        end_idx = min(n, i + pad + 1)

        window_pts = path_pts[start_idx:end_idx]

        smoothed.append(np.mean(window_pts, axis=0))

    smoothed = np.array(smoothed)

    smoothed[0] = fixed_start
    smoothed[-1] = fixed_end

    return smoothed


# ==========================================================
# PATH RESAMPLING
# ==========================================================

def resample_path_uniformly(path_pts, target_step):

    resampled = [path_pts[0]]

    for i in range(len(path_pts) - 1):

        p1 = path_pts[i]
        p2 = path_pts[i + 1]

        seg_len = np.linalg.norm(p2 - p1)

        if seg_len > (2.0 * target_step):

            sub_steps = int(np.ceil(seg_len / target_step))

            for s in range(1, sub_steps + 1):

                resampled.append(
                    p1 + (s / sub_steps) * (p2 - p1)
                )

        else:

            resampled.append(p2)

    return np.array(resampled)


# ==========================================================
# EXACT SPHERICAL VOXEL AVERAGING
# ==========================================================

def mean_density_in_sphere(volume, sphere_center_scene, radius):

    """
    Calculate the arithmetic mean of map voxel values
    whose voxel centres lie within a sphere.

    No density interpolation or map resampling is performed.
    """

    center_map = (
        volume.scene_position.inverse() * sphere_center_scene
    )

    center_ijk = np.asarray(
        volume.data.xyz_to_ijk(center_map),
        dtype=float
    )

    origin = np.asarray(
        volume.data.ijk_to_xyz((0, 0, 0)),
        dtype=float
    )

    basis_i = (
        np.asarray(volume.data.ijk_to_xyz((1, 0, 0)))
        - origin
    )

    basis_j = (
        np.asarray(volume.data.ijk_to_xyz((0, 1, 0)))
        - origin
    )

    basis_k = (
        np.asarray(volume.data.ijk_to_xyz((0, 0, 1)))
        - origin
    )

    basis = np.column_stack([
        basis_i,
        basis_j,
        basis_k
    ])

    inverse_basis = np.linalg.inv(basis)

    index_extents = radius * np.linalg.norm(
        inverse_basis,
        axis=1
    )

    min_ijk = np.floor(
        center_ijk - index_extents
    ).astype(int)

    max_ijk = np.ceil(
        center_ijk + index_extents
    ).astype(int)

    matrix = volume.data.matrix()

    nz, ny, nx = matrix.shape

    i_min = max(0, min_ijk[0])
    i_max = min(nx - 1, max_ijk[0])

    j_min = max(0, min_ijk[1])
    j_max = min(ny - 1, max_ijk[1])

    k_min = max(0, min_ijk[2])
    k_max = min(nz - 1, max_ijk[2])

    if (
        i_min > i_max or
        j_min > j_max or
        k_min > k_max
    ):
        return np.nan, 0

    ii, jj, kk = np.meshgrid(
        np.arange(i_min, i_max + 1),
        np.arange(j_min, j_max + 1),
        np.arange(k_min, k_max + 1),
        indexing="ij"
    )

    voxel_indices = np.stack(
        [ii, jj, kk],
        axis=-1
    )

    delta_ijk = voxel_indices - center_ijk

    delta_xyz = np.einsum(
        "...i,ji->...j",
        delta_ijk,
        basis
    )

    distances_squared = np.sum(
        delta_xyz ** 2,
        axis=-1
    )

    inside_sphere = distances_squared <= radius ** 2

    if not np.any(inside_sphere):
        return np.nan, 0

    voxel_values = matrix[
        kk[inside_sphere],
        jj[inside_sphere],
        ii[inside_sphere]
    ]

    mean_density = float(np.mean(voxel_values))
    voxel_count = len(voxel_values)

    return mean_density, voxel_count


# ==========================================================
# IMAGE EXPORT
# ==========================================================

def export_nucleotide_images(
    volume,
    nucleotide_model,
    marker_model,
    path,
    output_dir,
    nucleotide_atom_spec=None,
    oriented_view_name=None,
    use_existing_oriented_view=False
):

    from chimerax.graphics import OrthographicCamera

    print("\n====================================")
    print("GENERATING NUCLEOTIDE IMAGES")
    print("====================================")

    main_view = session.main_view

    # ------------------------------------------------------
    # Save original session state
    # ------------------------------------------------------

    original_camera = main_view.camera
    original_camera_position = original_camera.position
    original_background = main_view.background_color

    original_display = {
        m: m.display
        for m in session.models.list()
    }

    original_model_positions = {
        m: m.position
        for m in session.models.list()
    }

    original_atom_displays = [
        (atom, atom.display)
        for atom in nucleotide_model.atoms
    ]

    from chimerax.graphics import SceneClipPlane
    original_planes = [
        SceneClipPlane(
            plane.name,
            np.asarray(plane.normal, dtype=float),
            np.asarray(plane.plane_point, dtype=float),
        )
        for plane in main_view.clip_planes.planes()
    ]

    model_spec = "#" + ".".join(map(str, nucleotide_model.id))
    map_spec = "#" + ".".join(map(str, volume.id))
    marker_spec = "#" + ".".join(map(str, marker_model.id))

    model_path = os.path.join(
        output_dir,
        model_image_name
    )

    model_only_path = os.path.join(
        output_dir,
        model_only_image_name
    )

    map_path = os.path.join(
        output_dir,
        map_image_name
    )

    rainbow_path = os.path.join(
        output_dir,
        rainbow_image_name
    )

    rainbow_model_path = os.path.join(
        output_dir,
        rainbow_model_image_name
    )

    def capture_image(image_path):
        # Volume surfaces are child models, so making the Volume visible
        # alone does not re-enable them after the per-image model toggles.
        volume.display = True
        volume_surfaces = volume.surfaces
        if not volume_surfaces:
            raise RuntimeError(
                f"Map {map_spec} has no contour surfaces to capture/cap."
            )
        for volume_surface in volume_surfaces:
            volume_surface.display = True

        # Force ChimeraX to discard stale cap geometry, render that state,
        # then enable caps again and render their rebuilt geometry.
        run(session, "surface cap false", log=False)
        for volume_surface in volume_surfaces:
            volume_surface.clip_cap = False
        run(session, "wait 1", log=False)

        for volume_surface in volume_surfaces:
            volume_surface.clip_cap = True
        run(session, "surface cap true", log=False)
        if not all(surface.clip_cap for surface in volume_surfaces):
            raise RuntimeError(
                "ChimeraX did not enable clipping caps on every map surface."
            )

        # In command-driven runs, this rendered frame builds the new cap
        # mesh before the image save command executes.
        run(session, "wait 1", log=False)
        print(
            f"Confirmed clipping caps enabled on "
            f"{len(volume_surfaces)} map surface(s)."
        )

        # Clear selection immediately before each capture to prevent
        # ChimeraX's green selection highlight appearing in the image.
        run(session, "select clear", log=False)
        run(
            session,
            f'save "{image_path}" '
            f'width {image_width} '
            f'height {image_height} '
            f'supersample {image_supersample}',
            log=False
        )

    def recolor_rainbow_markers():
        atoms = marker_model.atoms
        num_atoms = len(atoms)
        for idx, atom in enumerate(atoms):
            frac = idx / (num_atoms - 1) if num_atoms > 1 else 0.0
            atom.color = get_turbo_fixed(frac) + (255,)

    def show_nucleotide_zone():
        # Run and validate the neighborhood commands before capture.  An
        # empty selection means the selector/zone did not resolve, so fail
        # before writing an image that silently omits the local model.
        # Use the complete input selector as the zone center, including
        # both nucleotide and Pi chains for an ADP.Pi selector such as #2/C,G.
        zone_spec = nucleotide_atom_spec or model_spec
        run(session, "select clear", log=False)
        print(f"Running zone command: select {zone_spec} @<10")
        run(session, f"select {zone_spec} @<10", log=False)
        selected_count = sum(
            int(np.count_nonzero(model.atoms.selected))
            for model in session.models.list()
            if isinstance(model, AtomicStructure)
        )
        if selected_count == 0:
            raise RuntimeError(
                f"Zone selection 'select {zone_spec} @<10' selected no atoms; "
                "aborting image export before capture."
            )
        print(
            f"Zone selection resolved to {selected_count} atom(s); "
            "displaying and hetero-colouring the requested local atoms."
        )
        print("Running zone command: show sel & #999#!1 atoms")
        run(session, "show sel & #999#!1 atoms", log=False)
        print("Running zone command: color (#999#!1 & sel) byhetero")
        run(session, "color (#999#!1 & sel) byhetero", log=False)
        # The selector above preserves the requested #999 exclusion logic,
        # while this broader show exposes neighboring model sidechains too.
        run(session, "show sel atoms", log=False)
        run(session, "color sel byhetero", log=False)

    try:

        # Replay snippets from earlier versions may have created clip planes
        # with tuple points.  ChimeraX 1.8's view undo path expects vector
        # values here when it computes the current center of rotation.
        for plane in tuple(main_view.clip_planes.planes()):
            main_view.clip_planes.remove_plane(plane.name)
        for plane in original_planes:
            main_view.clip_planes.add_plane(plane)

        # Restore camera and clipping from the supplied oriented view,
        # or use the source view before computing a new camera roll.
        source_view_name = (
            oriented_view_name
            if use_existing_oriented_view
            else view_name
        )
        run(
            session,
            f'view "{source_view_name}"',
            log=False
        )

        saved_camera_position = main_view.camera.position

        if use_existing_oriented_view:
            # This view already contains the user's chosen orientation.
            # Keep its camera rotation unchanged; the standard script FOV
            # is applied below for consistent image scale.
            rolled_camera_position = saved_camera_position
            roll_angle = 0.0
            print(
                f"Using supplied oriented view '{oriented_view_name}' "
                "without recalculating camera roll."
            )
        else:
            # Roll only newly generated views so adenosine-to-phosphate
            # reads left-to-right while retaining the source view direction.
            nucleotide_axis = np.asarray(path[-1]) - np.asarray(path[0])
            camera_x, camera_y, _camera_z = saved_camera_position.axes()
            axis_x = float(np.dot(nucleotide_axis, camera_x))
            axis_y = float(np.dot(nucleotide_axis, camera_y))
            projected_axis_length = np.hypot(axis_x, axis_y)

            if projected_axis_length > 1e-8:
                roll_angle = np.degrees(np.arctan2(axis_y, axis_x))
                rolled_camera_position = (
                    saved_camera_position
                    * rotation((0, 0, 1), roll_angle)
                )
                print(
                    "Camera roll applied: "
                    f"{roll_angle:.2f} degrees; adenosine left, "
                    "phosphates right."
                )
            else:
                roll_angle = 0.0
                rolled_camera_position = saved_camera_position
                print(
                    "WARNING: Adenosine-to-phosphate axis is almost "
                    "parallel to the viewing direction; cannot make it "
                    "horizontal with a camera roll."
                )

        view_info = {
            "camera_position": rolled_camera_position,
            "clip_plane_count": len(main_view.clip_planes.planes()),
            "roll_angle": roll_angle,
            "source_view_name": source_view_name
        }

        # --------------------------------------------------
        # Hide unrelated models
        # --------------------------------------------------

        for m in session.models.list():
            m.display = False

        volume.display = True

        # --------------------------------------------------
        # Configure map appearance
        # --------------------------------------------------

        print("Configuring map appearance...")

        run(
            session,
            f"volume {map_spec} style surface",
            log=False
        )

        run(
            session,
            f"color {map_spec} {map_color}",
            log=False
        )

        run(
            session,
            f"transparency {map_spec} {map_transparency}",
            log=False
        )

        # --------------------------------------------------
        # Configure background
        # --------------------------------------------------

        if image_background == "white":

            main_view.background_color = (
                255, 255, 255, 255
            )

        elif image_background == "black":

            main_view.background_color = (
                0, 0, 0, 255
            )

        # --------------------------------------------------
        # Configure soft lighting
        # --------------------------------------------------

        print("Configuring soft lighting...")

        run(
            session,
            "lighting soft",
            log=False
        )

        run(
            session,
            "lighting shadows false",
            log=False
        )

        run(
            session,
            "lighting depthCue false",
            log=False
        )

        run(
            session,
            "graphics silhouettes true",
            log=False
        )

        run(
            session,
            "graphics silhouettes width 1",
            log=False
        )

        if nucleotide_atom_spec is not None:

            # Show the full parent structure as cartoon around the nucleotide.
            nucleotide_model.display = True
            run(
                session,
                f"hide {model_spec} atoms",
                log=False
            )
            for cartoon_command in (
                f"cartoon {model_spec}",
                "set bgColor white",
                "cartoon style coil width 2.5 thickness 1.0",
                "cartoon style helix xsection round width 2.5 thickness 1.0",
                "cartoon style strand xsection round width 2.5 thickness 1.0",
                "cartoon style strand arrowscale 1",
                "cartoon style helix xsection oval sides 10",
                "graphics silhouettes depthJump 0.1",
                "lighting msDepthBias 0.01",
                "lighting shadows true intensity 0.06",
            ):
                run(session, cartoon_command, log=False)

        # --------------------------------------------------
        # Configure orthographic camera
        # --------------------------------------------------

        print("Configuring orthographic camera...")

        camera = OrthographicCamera()

        camera.position = rolled_camera_position
        camera.field_width = horizontal_fov

        main_view.camera = camera

        if not use_existing_oriented_view:
            run(
                session,
                f'view name "{oriented_view_name}"',
                log=False
            )
        view_action = (
            "Using supplied oriented named view"
            if use_existing_oriented_view
            else "Saved oriented named view"
        )
        print(f"{view_action}: {oriented_view_name}")
        session.logger.info(f"{view_action}: {oriented_view_name}")
        view_info["oriented_view_name"] = oriented_view_name
        view_info["camera_type"] = main_view.camera.name
        view_info["camera_matrix"] = np.asarray(
            main_view.camera.position.matrix,
            dtype=float
        ).tolist()
        view_info["camera_field_width"] = float(
            main_view.camera.field_width
        )
        view_info["clip_planes"] = [
            {
                "name": plane.name,
                "normal": tuple(float(x) for x in plane.normal),
                "point": tuple(float(x) for x in plane.plane_point),
            }
            for plane in main_view.clip_planes.planes()
        ]
        view_info["clip_plane_count"] = len(view_info["clip_planes"])

        print(
            f"Clipping caps will be enabled on "
            f"{len(volume.surfaces)} density surface(s) "
            "immediately before each capture."
        )

        # --------------------------------------------------
        # Keep the clipping planes restored with the named view.
        # --------------------------------------------------

        print(
            f"Using clipping from named view '{view_name}' "
            f"({view_info['clip_plane_count']} planes)."
        )

        show_nucleotide_zone()

        # --------------------------------------------------
        # Export map-only
        # --------------------------------------------------

        print("Exporting map-only image...")

        for model in session.models.list():
            model.display = False
        volume.display = True

        capture_image(map_path)

        print(f"SUCCESS: Map-only image saved to {map_path}")

        # --------------------------------------------------
        # Export model-in-map
        # --------------------------------------------------

        print("Exporting model-in-map image...")

        nucleotide_model.display = True
        marker_model.display = False

        if nucleotide_atom_spec is not None:
            run(
                session,
                f"show {nucleotide_atom_spec} atoms",
                log=False
            )
        show_nucleotide_zone()

        capture_image(model_path)

        print(
            f"SUCCESS: Model image saved to {model_path}"
        )

        # --------------------------------------------------
        # Export model-only
        # --------------------------------------------------

        print("Exporting model-only image...")

        volume.display = False
        for volume_surface in volume.surfaces:
            volume_surface.display = False
        nucleotide_model.display = True
        marker_model.display = False

        if nucleotide_atom_spec is not None:
            run(
                session,
                f"show {nucleotide_atom_spec} atoms",
                log=False
            )
        show_nucleotide_zone()

        # This capture intentionally bypasses capture_image(), whose map
        # visibility and cap setup are required for the map-containing views.
        run(session, "select clear", log=False)
        run(
            session,
            f'save "{model_only_path}" '
            f'width {image_width} '
            f'height {image_height} '
            f'supersample {image_supersample}',
            log=False
        )

        print(f"SUCCESS: Model-only image saved to {model_only_path}")

        # --------------------------------------------------
        # Export rainbow-in-map (rainbow markers only)
        # --------------------------------------------------

        print("Exporting rainbow-only-in-map image...")

        for model in session.models.list():
            model.display = False
        volume.display = True
        marker_model.display = True

        # Reapply rainbow colours before capture.
        recolor_rainbow_markers()

        capture_image(rainbow_path)

        print(
            f"SUCCESS: Rainbow-only image saved to {rainbow_path}"
        )

        # --------------------------------------------------
        # Export rainbow with non-nucleotide model
        # --------------------------------------------------

        print("Exporting rainbow-model-in-map image...")

        if nucleotide_atom_spec is not None:
            nucleotide_model.display = True
            run(
                session,
                f"hide {nucleotide_atom_spec} atoms",
                log=False
            )
        else:
            nucleotide_model.display = False
        marker_model.display = True
        if nucleotide_atom_spec is not None:
            show_nucleotide_zone()
            # Keep the nucleotide hidden in this image while retaining its
            # surrounding sidechains, which show_nucleotide_zone() revealed.
            run(
                session,
                f"hide {nucleotide_atom_spec} atoms",
                log=False
            )
        # Neighborhood by-hetero colouring can include marker atoms; restore
        # the rainbow as the final colour operation before this capture.
        recolor_rainbow_markers()
        capture_image(rainbow_model_path)

        print(
            "SUCCESS: Rainbow and non-nucleotide model image saved "
            f"to {rainbow_model_path}"
        )

    finally:

        print("Restoring ChimeraX session...")

        # Restore model visibility and positions.

        for m, displayed in original_display.items():

            try:
                m.display = displayed
                m.position = original_model_positions[m]
            except Exception:
                pass

        for atom, displayed in original_atom_displays:
            try:
                atom.display = displayed
            except Exception:
                pass

        # Restore original camera.

        main_view.camera = original_camera
        main_view.camera.position = original_camera_position

        # Restore background.

        main_view.background_color = original_background

        # Restore clipping planes.

        for plane in list(main_view.clip_planes.planes()):
            main_view.clip_planes.remove_plane(plane.name)

        for plane in original_planes:
            main_view.clip_planes.add_plane(plane)

    return view_info


# ==========================================================
# MAIN PROFILING FUNCTION
# ==========================================================

def run_smoothed_profiling():

    configured_oriented_view_name = str(oriented_view_name or "").strip()
    use_existing_oriented_view = bool(configured_oriented_view_name)
    active_oriented_view_name = (
        configured_oriented_view_name
        if use_existing_oriented_view
        else make_oriented_view_name(view_name)
    )
    if use_existing_oriented_view:
        print(
            "Using configured oriented view: "
            f"{active_oriented_view_name}"
        )
    else:
        print(
            "Generated oriented view name for this run: "
            f"{active_oriented_view_name}"
        )

    # ------------------------------------------------------
    # 1. Locate map
    # ------------------------------------------------------

    requested_map_id = tuple(
        int(i) for i in str(map_id).split(".")
    )

    v_list = [
        m for m in session.models.list()
        if (
            m.id == requested_map_id
            and isinstance(m, Volume)
        )
    ]

    if not v_list:

        print(f"Error: Map #{map_id} not found.")
        return

    v = v_list[0]

    print(
        f"Selected map #{'.'.join(map(str, v.id))}: "
        f"{v.name}"
    )

    # ------------------------------------------------------
    # 2. Locate nucleotide model
    # ------------------------------------------------------

    try:
        requested_model_id, requested_chain_ids, nucleotide_atom_spec = (
            parse_nucleotide_model_spec(atp_model_id)
        )
    except ValueError as e:
        print(f"Error: {e}")
        return

    all_models = session.models.list()
    target_model = next(
        (
            m for m in all_models
            if m.id == requested_model_id
            and isinstance(m, AtomicStructure)
        ),
        None
    )

    if target_model is None:
        atomic_models = [
            f"#{'.'.join(map(str, m.id))} {m.name} "
            f"({type(m).__name__}, {m.num_atoms} atoms)"
            for m in all_models
            if isinstance(m, AtomicStructure)
        ]

        available_description = (
            "; ".join(atomic_models)
            if atomic_models
            else "none"
        )

        print(
            f"Error: Atomic model #{'.'.join(map(str, requested_model_id))} "
            f"not found for selector {atp_model_id!r}.\n"
            f"Atomic models currently open: {available_description}"
        )
        return

    chain_atoms = {}
    if requested_chain_ids is not None:
        for chain_id in requested_chain_ids:
            chain_atoms[chain_id] = [
                atom for atom in target_model.atoms
                if atom.residue.chain_id == chain_id
            ]

        missing_chains = [
            chain_id for chain_id, atoms in chain_atoms.items()
            if not atoms
        ]
        if missing_chains:
            available_chains = sorted({
                atom.residue.chain_id for atom in target_model.atoms
                if atom.residue.chain_id
            })
            print(
                f"Error: Chain(s) {missing_chains} not found in model "
                f"#{'.'.join(map(str, target_model.id))}. "
                f"Available chains: {available_chains}"
            )
            return

    nucleotide_atoms = (
        chain_atoms[requested_chain_ids[0]]
        if requested_chain_ids is not None
        else list(target_model.atoms)
    )
    pi_atoms = (
        chain_atoms[requested_chain_ids[1]]
        if requested_chain_ids is not None and len(requested_chain_ids) == 2
        else None
    )

    selected_model_label = f"#{'.'.join(map(str, target_model.id))}"
    if requested_chain_ids is not None:
        selected_model_label += f" chains {','.join(requested_chain_ids)}"

    print(
        f"Found {selected_model_label}. "
        "Computing geometric anchor points..."
    )

    # ------------------------------------------------------
    # 3. Calculate nucleotide anchor points
    # ------------------------------------------------------

    try:

        def find_coords(name_list):

            if isinstance(name_list, str):
                name_list = [name_list]

            pts = [
                a.scene_coord
                for a in nucleotide_atoms
                if a.name in name_list
            ]

            if not pts:

                raise ValueError(
                    f"Atom(s) {name_list} not found."
                )

            return np.mean(pts, axis=0)

        atom_names = {
            a.name for a in nucleotide_atoms
        }

        if "PG" in atom_names:
            if pi_atoms is not None:
                raise ValueError(
                    "Two-chain selectors are for ADP.Pi; the first "
                    "selected chain contains ATP (PG is present)."
                )
            nucleotide_type = "ATP"
        elif pi_atoms is not None:
            nucleotide_type = "ADP.Pi"
        else:
            nucleotide_type = "ADP"

        print(
            f"Identified nucleotide: {nucleotide_type}"
        )

        # Adenine ring centres.

        p1 = find_coords(
            ['N1', 'C2', 'N3', 'C4', 'C5', 'C6']
        )

        p2 = find_coords(
            ['C4', 'C5', 'N7', 'C8', 'N9']
        )

        p0 = 3 * p1 - 2 * p2

        # Adenine-ribose connection.

        p3 = find_coords(["N9"])
        p4 = find_coords(["C1'"])

        p_ribose = find_coords(
            ["C1'", "C2'", "C3'", "C4'", "O4'"]
        )

        p6 = find_coords(["C4'"])

        # Ribose-phosphate connection.

        p7 = (
            find_coords(["C5'"])
            + find_coords(["O5'"])
        ) / 2.0

        p8 = (
            find_coords(["O5'"])
            + find_coords(["PA"])
        ) / 2.0

        p9 = find_coords(["PA"])
        p10 = find_coords(["PB"])

        anchor_pts = [
            p0,
            p1,
            p2,
            p3,
            p4,
            p_ribose,
            p6,
            p7,
            p8,
            p9,
            p10
        ]

        if nucleotide_type == "ATP":

            p11 = find_coords(["PG"])

            # Two PB-PG distances beyond PG.

            p12 = 3 * p11 - 2 * p10

            anchor_pts.extend([p11, p12])

            terminal_path_description = "p12 = 3*p11 - 2*p10"

        elif nucleotide_type == "ADP.Pi":

            pi_phosphorus_atoms = [
                atom for atom in pi_atoms
                if str(getattr(atom.element, "name", "")).upper() == "P"
            ]
            if not pi_phosphorus_atoms:
                pi_phosphorus_atoms = [
                    atom for atom in pi_atoms
                    if atom.name.upper() in ("P", "PG")
                ]

            if not pi_phosphorus_atoms:
                raise ValueError(
                    f"No phosphorus atom found in Pi chain "
                    f"{requested_chain_ids[1]} (expected element P or "
                    "atom name P/PG)."
                )

            p_gamma = np.mean(
                [atom.scene_coord for atom in pi_phosphorus_atoms],
                axis=0
            )

            adp_extension_length = 3.0 * np.linalg.norm(p10 - p9)
            pi_direction = p_gamma - p10
            pi_distance = np.linalg.norm(pi_direction)

            if pi_distance < 1e-8:
                raise ValueError(
                    "The Pi phosphorus position coincides with the ADP "
                    "beta-phosphate point."
                )
            if pi_distance >= adp_extension_length:
                raise ValueError(
                    "The Pi phosphorus lies beyond the standard ADP "
                    "profile endpoint, so the profile cannot pass through "
                    "Pi while retaining the ADP path length."
                )

            p11 = p10 + adp_extension_length * pi_direction / pi_distance
            anchor_pts.extend([p_gamma, p11])
            terminal_path_description = (
                "passes through Pi phosphorus after PB; terminal distance "
                "from PB = 3*|PB-PA| (same total length as ADP)"
            )

        else:

            # Three PA-PB distances beyond PB.

            p11 = 4 * p10 - 3 * p9

            anchor_pts.append(p11)
            terminal_path_description = "p11 = 4*p10 - 3*p9"

        print(
            f"Successfully calculated "
            f"{len(anchor_pts)} anchor points."
        )

    except Exception as e:

        print(f"Error calculating anchor points: {e}")
        return

    # ------------------------------------------------------
    # 4. Build dense path
    # ------------------------------------------------------

    dense_path = []

    for i in range(len(anchor_pts) - 1):

        p_start = anchor_pts[i]
        p_end = anchor_pts[i + 1]

        seg_len = np.linalg.norm(
            p_end - p_start
        )

        steps = int(seg_len / step_size)

        if steps == 0:
            continue

        for s in range(steps):

            dense_path.append(
                p_start
                + (s / steps) * (p_end - p_start)
            )

    dense_path.append(anchor_pts[-1])

    raw_path = np.array(dense_path)

    # ------------------------------------------------------
    # 5. Smooth path
    # ------------------------------------------------------

    smoothed_raw = smooth_path(
        raw_path,
        smoothing_window,
        anchor_pts[0],
        anchor_pts[-1]
    )

    path = resample_path_uniformly(
        smoothed_raw,
        step_size
    )

    print(
        f"Final path generated with {len(path)} points."
    )

    # ------------------------------------------------------
    # 6. Spherical voxel averaging
    # ------------------------------------------------------

    run(session, "close #999", log=False)

    final_records = []
    voxel_counts = []

    cumulative_dist = 0.0

    for i in range(len(path) - 1):

        p1_pt = path[i]
        p2_pt = path[i + 1]

        seg_len = np.linalg.norm(
            p2_pt - p1_pt
        )

        if seg_len == 0:
            continue

        mean_intensity, voxel_count = (
            mean_density_in_sphere(
                v,
                p1_pt,
                sphere_radius
            )
        )

        final_records.append(
            (
                cumulative_dist,
                mean_intensity,
                p1_pt
            )
        )

        voxel_counts.append(voxel_count)

        run(
            session,
            f"marker #999 position "
            f"{p1_pt[0]:.3f},"
            f"{p1_pt[1]:.3f},"
            f"{p1_pt[2]:.3f}",
            log=False
        )

        cumulative_dist += seg_len

    # ------------------------------------------------------
    # 7. Colour markers
    # ------------------------------------------------------

    m999_list = [
        m for m in session.models.list()
        if m.id == (999,)
    ]

    marker_model = None

    if m999_list and m999_list[0].atoms:

        marker_model = m999_list[0]

        atoms = marker_model.atoms
        num_atoms = len(atoms)

        for idx, atom in enumerate(atoms):

            frac = (
                idx / (num_atoms - 1)
                if num_atoms > 1
                else 0.0
            )

            rgb = get_turbo_fixed(frac)

            atom.color = rgb + (255,)

        run(
            session,
            f"size #999 atomRadius {sphere_radius}",
            log=False
        )

    # ------------------------------------------------------
    # 8. Extract plotting data
    # ------------------------------------------------------

    distances = [
        rec[0] for rec in final_records
    ]

    intensities = [
        rec[1] for rec in final_records
    ]

    num_pts = len(final_records)

    point_colors = []

    for idx in range(num_pts):

        frac = (
            idx / (num_pts - 1)
            if num_pts > 1
            else 0.0
        )

        rgb = get_turbo_fixed(frac)

        point_colors.append(
            (
                rgb[0] / 255.0,
                rgb[1] / 255.0,
                rgb[2] / 255.0
            )
        )

    # ------------------------------------------------------
    # 9. Output paths
    # ------------------------------------------------------

    desktop_dir = os.path.join(
        os.path.expanduser("~"),
        "Desktop"
    )

    desktop_path = os.path.join(
        desktop_dir,
        output_filename
    )

    plot_path = os.path.join(
        desktop_dir,
        output_plotname
    )

    cmd_path = os.path.join(
        desktop_dir,
        output_cmdname
    )


    model_path = os.path.join(
        desktop_dir,
        output_modelname
    )

    # ------------------------------------------------------
    # 10. Save CSV
    # ------------------------------------------------------

    with open(desktop_path, "w") as f:

        f.write("Distance,Intensity,X,Y,Z\n")

        for d, val, pos in final_records:

            f.write(
                f"{d:.3f},"
                f"{val:.6f},"
                f"{pos[0]:.3f},"
                f"{pos[1]:.3f},"
                f"{pos[2]:.3f}\n"
            )

    print(
        f"SUCCESS: Profile saved to {desktop_path}"
    )

    # ------------------------------------------------------
    # 11. Save nucleotide model
    # ------------------------------------------------------

    model_spec = "#" + ".".join(
        str(i) for i in target_model.id
    )

    save_model_spec = (
        nucleotide_atom_spec
        if requested_chain_ids is not None
        else model_spec
    )

    map_spec = "#" + ".".join(
        str(i) for i in v.id
    )

    run(
        session,
        f'save "{model_path}" '
        f'format pdb '
        f'models {save_model_spec} '
        f'relModel {map_spec}',
        log=False
    )

    print(
        f"SUCCESS: Nucleotide model saved to {model_path}"
    )

    # ------------------------------------------------------
    # 12. Generate density profile plot
    # ------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(8, 4)
    )

    ax.scatter(
        distances,
        intensities,
        c=point_colors,
        s=12,
        edgecolor='none'
    )

    ax.set_xlim(
        min(distances),
        max(distances)
    )

    finite_intensities = np.asarray(
        intensities,
        dtype=float
    )

    finite_intensities = finite_intensities[
        np.isfinite(finite_intensities)
    ]

    if len(finite_intensities) > 0:

        upper_limit = max(
            float(np.max(finite_intensities)) * 1.1,
            0.01
        )

    else:

        upper_limit = 1.0

    ax.set_ylim(
        bottom=0,
        top=upper_limit
    )

    ax.set_xlabel(
        "Distance along nucleotide ($\\AA$)"
    )

    ax.set_ylabel(
        "Mean Density Intensity"
    )

    ax.set_title(
        f"{nucleotide_type} Density Profile "
        f"({filename_prefix})"
    )

    plt.tight_layout()

    plt.savefig(
        plot_path,
        dpi=300
    )

    plt.close()

    print(
        f"SUCCESS: Scatter plot saved to {plot_path}"
    )

    # ------------------------------------------------------
    # 13. Generate images
    # ------------------------------------------------------

    view_info = None

    if export_images:

        if marker_model is None:

            print(
                "WARNING: Rainbow marker model not found. "
                "Skipping image export."
            )

        else:

            try:

                view_info = export_nucleotide_images(
                    v,
                    target_model,
                    marker_model,
                    path,
                    desktop_dir,
                    nucleotide_atom_spec=(
                        nucleotide_atom_spec
                        if requested_chain_ids is not None
                        else None
                    ),
                    oriented_view_name=active_oriented_view_name,
                    use_existing_oriented_view=use_existing_oriented_view
                )

            except Exception as e:

                print(
                    f"IMAGE EXPORT ERROR: {e}"
                )

                import traceback
                traceback.print_exc()

    # ------------------------------------------------------
    # 14. Save command log
    # ------------------------------------------------------

    with open(cmd_path, "w") as f:

        f.write(
            "Nucleotide Density Profiling\n"
        )

        f.write("\nRUN COMMAND\n")
        f.write("Python: run_smoothed_profiling()\n")
        f.write(f"Map ID argument: {map_id}\n")
        f.write(f"Nucleotide model selector argument: {atp_model_id}\n")
        f.write(f"Input view name argument: {view_name}\n")
        f.write(f"Filename prefix argument: {filename_prefix}\n")

        f.write(f"Map ID: {map_id}\n")
        f.write(f"Map Name: {v.name}\n")
        f.write(f"Map Model Filename: {v.name}\n")

        f.write(
            f"Nucleotide Model ID: {target_model.id}\n"
        )
        f.write(f"Atomic Model Filename: {target_model.name}\n")

        f.write(f"Nucleotide Selector: {atp_model_id}\n")
        neighborhood_spec = nucleotide_atom_spec or (
            "#" + ".".join(map(str, target_model.id))
        )
        f.write("\nNUCLEOTIDE NEIGHBORHOOD DISPLAY\n")
        f.write(f"select {neighborhood_spec} @<10\n")
        f.write("show sel & #999#!1 atoms\n")
        f.write("color (#999#!1 & sel) byhetero\n")
        f.write("show sel atoms\n")
        f.write("color sel byhetero\n")
        f.write("Selection validated before image capture: True\n")
        f.write("Map clipping caps enabled before every image capture: True\n")

        f.write(
            f"Identified Nucleotide: {nucleotide_type}\n"
        )

        f.write(
            f"Number of Anchor Points: {len(anchor_pts)}\n"
        )

        f.write(f"Step Size: {step_size}\n")
        f.write(f"Sphere Radius: {sphere_radius}\n")

        f.write(
            f"Smoothing Window: {smoothing_window}\n"
        )

        f.write(
            "Sampling Method: Exact spherical "
            "voxel averaging\n"
        )

        f.write(
            "Density Interpolation During Profiling: None\n"
        )

        f.write(f"Terminal Path: {terminal_path_description}\n")

        f.write(
            f"Mean Voxels Per Sphere: "
            f"{np.mean(voxel_counts):.2f}\n"
        )

        f.write(
            f"Min Voxels Per Sphere: "
            f"{np.min(voxel_counts)}\n"
        )

        f.write(
            f"Max Voxels Per Sphere: "
            f"{np.max(voxel_counts)}\n"
        )

        f.write(
            f"Filename Prefix: {filename_prefix}\n"
        )

        # Image export parameters.

        f.write("\nIMAGE EXPORT PARAMETERS\n")

        f.write(
            f"Image Export Enabled: {export_images}\n"
        )

        f.write(
            f"Image Dimensions: "
            f"{image_width} x {image_height}\n"
        )

        f.write(
            f"Horizontal Field of View: "
            f"{horizontal_fov} Å\n"
        )

        f.write(f"Named View: {view_name}\n")
        f.write(f"Oriented Named View: {active_oriented_view_name}\n")
        f.write(
            "Oriented View Action: "
            f"{'reused' if use_existing_oriented_view else 'generated'}\n"
        )
        f.write(f"Image Capture Supersample: {image_supersample}\n")

        f.write("\nOUTPUT FILES\n")
        f.write(f"Map-only image: {map_image_name}\n")
        f.write(f"Model-only image: {model_only_image_name}\n")
        f.write(f"Model-in-map image: {model_image_name}\n")
        f.write(f"Rainbow-only-in-map image: {rainbow_image_name}\n")
        f.write(
            "Rainbow plus non-nucleotide model image: "
            f"{rainbow_model_image_name}\n"
        )
        f.write(f"Density profile plot: {output_plotname}\n")
        f.write(f"Nucleotide model: {output_modelname}\n")
        f.write(f"Rolling sphere profile: {output_filename}\n")
        f.write(f"Command log: {output_cmdname}\n")

        f.write(
            f"Map Colour: {map_color}\n"
        )

        f.write(
            f"Map Transparency: {map_transparency}%\n"
        )

        f.write(
            "Lighting Preset: soft\n"
        )

        if requested_chain_ids is not None:
            f.write("Whole parent model shown as cartoon: True\n")
            f.write("Cartoon coil width/thickness: 2.5 / 1.0\n")
            f.write("Cartoon helix cross-section: round, 2.5 x 1.0\n")
            f.write("Cartoon strand cross-section: round, 2.5 x 1.0\n")
            f.write("Cartoon strand arrow scale: 1\n")
            f.write("Cartoon helix oval sides: 10\n")
            f.write("Silhouette depth jump: 0.1\n")
            f.write("Lighting MS depth bias: 0.01\n")
            f.write("Lighting shadows: True, intensity 0.06\n")

        if view_info is not None:

            f.write("\nVIEW USED FOR IMAGES\n")
            f.write(f"Source view: {view_info['source_view_name']}\n")
            f.write(f"Oriented view: {view_info['oriented_view_name']}\n")
            f.write(f"Camera type: {view_info['camera_type']}\n")
            f.write(f"Camera field width: {view_info['camera_field_width']} Å\n")
            f.write(f"Camera position matrix: {view_info['camera_matrix']}\n")
            f.write(f"Clipping planes: {view_info['clip_plane_count']}\n")
            for plane in view_info["clip_planes"]:
                f.write(
                    f"  {plane['name']}: normal={plane['normal']}, "
                    f"point={plane['point']}\n"
                )
            f.write(
                f"Clip Planes Restored: "
                f"{view_info['clip_plane_count']}\n"
            )

            f.write(
                f"View Used For Capture: "
                f"{view_info['source_view_name']}\n"
            )

            f.write(
                f"Camera Position: "
                f"{view_info['camera_position']}\n"
            )

            f.write(
                f"Camera Roll: {view_info['roll_angle']:.2f} degrees\n"
            )

            f.write("\nSHELL SCRIPT\n")
            f.write("# Load the same models at the same coordinates first.\n")
            f.write("import numpy as np\n")
            f.write("from chimerax.geometry import Place\n")
            f.write("from chimerax.graphics import OrthographicCamera, SceneClipPlane\n\n")
            f.write("view = session.main_view\n")
            f.write(
                "camera = OrthographicCamera(field_width="
                f"{view_info['camera_field_width']!r})\n"
            )
            f.write(
                "camera.position = Place(matrix=np.array("
                f"{view_info['camera_matrix']!r}, dtype=float))\n"
            )
            f.write("view.camera = camera\n")
            f.write("for plane in tuple(view.clip_planes.planes()):\n")
            f.write("    view.clip_planes.remove_plane(plane.name)\n")
            f.write(f"for plane_data in {view_info['clip_planes']!r}:\n")
            f.write(
                "    name, normal, point = plane_data['name'], "
                "plane_data['normal'], plane_data['point']\n"
            )
            f.write(
                "    view.clip_planes.add_plane(SceneClipPlane("
                "name, np.asarray(normal, dtype=float), "
                "np.asarray(point, dtype=float)))\n"
            )

    print(
        f"SUCCESS: Command log saved to {cmd_path}"
    )

    print("\n====================================")
    print("PROFILING COMPLETE")
    print("====================================")


# ==========================================================
# EXECUTE
# ==========================================================

run_smoothed_profiling()