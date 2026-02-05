import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon, FancyArrowPatch

# ============================
# ROTATION CURVE MODELS
# ============================
# This section defines different rotation curve models used to simulate galaxy kinematics.
# The rotation curve describes how rotational velocity varies with radius.


def rotation_curve(R, Vc=150.0, Rt=2.0, s_out=0.0):
    """
    Rotation curve following Equation (1):
    V(r) = Vc * tanh(r/Rt) + s_out * r

    Parameters:
    -----------
    R : array-like
        Radial distance in kpc
    Vc : float
        Characteristic velocity in km/s (default: 150)
    Rt : float
        Transition radius in kpc (default: 2)
    s_out : float
        Outer slope in km/s/kpc (default: 0)
        s_out = 0  -> flat
        s_out > 0  -> rising
        s_out < 0  -> declining
    """
    R = np.asarray(R)
    return Vc * np.tanh(R / Rt) + s_out * R


# Flat rotation curve: velocity plateaus at large radii
def rc_flat(R, Vc=150.0, Rt=2.0):
    """Flat rotation curve (s_out = 0)"""
    return rotation_curve(R, Vc=Vc, Rt=Rt, s_out=0.0)


# Rising rotation curve: velocity increases at large radii
def rc_rising(R, Vc=150.0, Rt=2.0, s_out=6.0):
    """Rising rotation curve (s_out = 6 km/s/kpc)"""
    return rotation_curve(R, Vc=Vc, Rt=Rt, s_out=s_out)


# Declining rotation curve: velocity decreases at large radii
def rc_declining(R, Vc=150.0, Rt=2.0, s_out=-6.0):
    """Declining rotation curve (s_out = -6 km/s/kpc)"""
    return rotation_curve(R, Vc=Vc, Rt=Rt, s_out=s_out)


# ============================
# GEOMETRY HELPERS
# ============================
# This section contains coordinate transformation functions that convert between
# sky coordinates and disk-aligned coordinates. These are essential for projecting
# the 3D disk kinematics onto the 2D observed sky.


def rotate_sky_to_xpyp(x, y, PA_deg):
    """
    Sky (x east, y north) -> (x', y') where:
    x' along major axis, y' along minor axis.
    PA measured from north to east (astronomy convention).
    """
    PA = np.deg2rad(PA_deg)
    xp = x * np.sin(PA) + y * np.cos(PA)
    yp = x * np.cos(PA) - y * np.sin(PA)
    return xp, yp


def xpyp_to_sky(xp, yp, PA_deg):
    """
    Inverse of rotate_sky_to_xpyp (same formula; the transform is its own inverse).
    """
    PA = np.deg2rad(PA_deg)
    x = xp * np.sin(PA) + yp * np.cos(PA)
    y = xp * np.cos(PA) - yp * np.sin(PA)
    return x, y


def sky_to_disk_coords(x, y, PA_deg, inc_deg, tilt_sign=+1):
    """
    Apply PA rotation then deproject by inclination.
    tilt_sign controls which side is "near": it flips the meaning of +y'.
    (Geometrically: it flips the sign of the disk normal's y-component.)
    """
    # Step 1: Rotate sky coordinates to align with disk major/minor axes
    xp, yp = rotate_sky_to_xpyp(x, y, PA_deg)

    inc = np.deg2rad(inc_deg)
    cosi = np.clip(
        np.cos(inc), 1e-3, 1.0
    )  # Protect against division by zero at edge-on

    # Step 2: Deproject by inclination angle to recover intrinsic disk coordinates
    # At face-on (inc=0): yd = yp/1 = yp
    # At edge-on (inc=90): yd = yp/0 -> infinity (disk appears as a line)
    xd = xp  # Major axis unchanged by deprojection
    yd = yp / cosi  # Minor axis stretched by 1/cos(inc)

    # tilt_sign flips which half-disk is "near" vs "far" from observer
    # Used for visualization, doesn't affect velocity calculations
    return xd, yd, xp, yp


def vlos_map(xg, yg, PA_deg, inc_deg, vrot_func, vsys=0.0, tilt_sign=+1):
    """
    Compute line-of-sight velocity (vlos) on a 2D sky grid.
    This projects the disk rotation velocity onto the line-of-sight direction.
    """
    # Step 1: Convert sky coordinates to disk coordinates
    xd, yd, xp, yp = sky_to_disk_coords(xg, yg, PA_deg, inc_deg, tilt_sign=tilt_sign)

    # Step 2: Calculate radius and azimuthal angle in disk plane
    R = np.hypot(xd, yd)  # Distance from disk center
    cos_theta = np.zeros_like(R)  # Cosine of azimuthal angle
    m = R > 0
    cos_theta[m] = xd[m] / R[m]  # cos(theta) = x/R

    # Step 3: Calculate the rotation velocity from the model
    inc = np.deg2rad(inc_deg)
    vrot = vrot_func(R)  # Model velocity from rotation curve

    # Step 4: Project rotation velocity onto line-of-sight (z-direction)
    # vlos = vsys + vrot * sin(inc) * cos(theta)
    # Factor sin(inc)*cos(theta) comes from geometry:
    #   - sin(inc): component of velocity projected along z-direction
    #   - cos(theta): only x-directed motion contributes to z-projection
    vlos = vsys + vrot * np.sin(inc) * cos_theta
    return vlos, R, xp, yp


def vlos_along_horizontal_slit(
    x, y0, PA_deg, inc_deg, vrot_func, vsys=0.0, tilt_sign=+1
):
    """
    Compute vlos along a horizontal slit at fixed y=y0.
    This is useful for comparing with observational slit spectroscopy.
    """
    y = np.full_like(x, y0, dtype=float)  # Create horizontal line at y=y0
    vlos, R, xp, yp = vlos_map(
        x, y, PA_deg, inc_deg, vrot_func, vsys=vsys, tilt_sign=tilt_sign
    )
    return vlos, R, xp, yp


def disk_outline_sky(PA_deg, inc_deg, R_disk, n=240):
    """
    Project a circular disk (radius R_disk in disk plane) to the sky as an ellipse.
    Returns x,y arrays in sky coordinates.
    This shows the apparent edge of the disk as seen by the observer.
    """
    # Step 1: Create a circle in the disk plane
    th = np.linspace(0.0, 2.0 * np.pi, n)
    xd = R_disk * np.cos(th)
    yd = R_disk * np.sin(th)

    # Step 2: Project to sky plane (x'y' coordinates)
    inc = np.deg2rad(inc_deg)
    cosi = np.clip(np.cos(inc), 1e-3, 1.0)
    xp = xd  # Major axis unchanged
    yp = yd * cosi  # Minor axis compressed by cos(inc)

    # Step 3: Apply position angle rotation to get sky coordinates
    x, y = xpyp_to_sky(xp, yp, PA_deg)
    return x, y


def rotation_arrow_on_ellipse(
    PA_deg, inc_deg, R_disk, handedness="right", theta0=0.0, frac=0.16
):
    """
    Compute a short arrow on the disk outline to indicate rotation direction.
    This arrow shows which way the disk is rotating (clockwise or counter-clockwise).

    Parameters:
    - handedness: "right" (CCW) or "left" (CW) as viewed from above disk
    - theta0: azimuthal angle where arrow is placed (in disk plane)
    - frac: arrow length as a fraction of R_disk
    """
    inc = np.deg2rad(inc_deg)
    cosi = np.clip(np.cos(inc), 1e-3, 1.0)

    # Step 1: Place a point on the disk edge at angle theta0
    xd = R_disk * np.cos(theta0)
    yd = R_disk * np.sin(theta0)

    # Step 2: Create tangent vector in direction of rotation
    # Tangent to circle at angle theta: (-sin(theta), cos(theta)) for CCW
    tx = -np.sin(theta0)
    ty = np.cos(theta0)

    # Step 3: Adjust direction based on handedness
    hand = str(handedness).lower()
    hand_sign = -1.0 if hand == "right" else 1.0  # "right"->CCW, so flip
    tx *= hand_sign
    ty *= hand_sign

    # Step 4: Project to sky plane and normalize
    xp = xd
    yp = yd * cosi
    txp = tx
    typ = ty * cosi
    x0, y0 = xpyp_to_sky(xp, yp, PA_deg)  # Arrow starting point
    dx, dy = xpyp_to_sky(txp, typ, PA_deg)  # Direction vector

    # Step 5: Normalize direction and apply arrow length
    dnorm = np.hypot(dx, dy)
    if dnorm > 0:
        dx /= dnorm
        dy /= dnorm
    length = frac * R_disk
    x1 = x0 + dx * length  # Arrow ending point
    y1 = y0 + dy * length
    return (x0, y0), (x1, y1)


def trailing_spiral_xy(
    PA_deg,
    inc_deg,
    R_disk,
    handedness="right",
    pitch_deg=20.0,
    turns=1.3,
    npts=400,
    theta_offset=0.0,
):
    """
    Generate a trailing logarithmic spiral in sky coordinates.
    Spiral arms in galaxies typically trail behind the direction of rotation.

    Parameters:
    - pitch_deg: pitch angle - controls how tightly the spiral is wound
    - turns: number of spiral turns (in units of 2π)
    - theta_offset: phase offset for multiple spiral arms
    """
    # Step 1: Set up spiral parameters
    inc = np.deg2rad(inc_deg)
    cosi = np.clip(np.cos(inc), 1e-3, 1.0)
    pitch = np.deg2rad(pitch_deg)
    b = np.tan(pitch)  # Logarithmic spiral growth rate

    # Step 2: Determine spiral winding direction
    hand = str(handedness).lower()
    # For trailing arms: opposite to rotation ("right"->CCW becomes CW spiral)
    rot_sign = 1.0 if hand == "right" else -1.0

    # Step 3: Generate spiral in parametric form (logarithmic spiral)
    # Parametric form: r = R_disk * exp(b*theta)
    theta_grow = np.linspace(0.0, 2.0 * np.pi * turns, npts)  # Angle parameter
    theta = rot_sign * theta_grow + theta_offset  # Apply rotation and offset

    # Step 4: Calculate radius growth (from center to R_disk)
    denom = np.exp(b) - 1.0
    s = (
        np.exp(b * theta_grow / (2.0 * np.pi * turns)) - 1.0
    ) / denom  # Normalized [0,1]
    r = R_disk * np.clip(s, 0.0, 1.0)  # Scale to disk radius

    # Step 5: Convert to Cartesian coordinates
    xd = r * np.cos(theta)
    yd = r * np.sin(theta)

    # Step 6: Project to sky coordinates
    xp = xd
    yp = yd * cosi  # Apply inclination foreshortening
    x, y = xpyp_to_sky(xp, yp, PA_deg)
    return x, y


# ============================
# NEAR/FAR AND ANGULAR MOMENTUM VISUALIZATION
# ============================
# This section handles visualization elements that indicate:
# 1. Which parts of the disk are "near" vs "far" from the observer
# 2. The direction of angular momentum (disk normal vector)


def disk_normal_vector(PA_deg, inc_deg, tilt_sign=+1):
    """
    Return a unit disk normal vector n in sky coords (x east, y north, z toward observer).
    The disk normal indicates the angular momentum direction.

    Construction:
      - Start with face-on disk: n0 = (0, 0, 1) pointing toward observer
      - Rotate around the major axis by the inclination angle

    tilt_sign: Flips which side is nearer to observer (changes sign of y-component)
    This is used only for visualization; actual LOS direction is always +z.
    """
    # Step 1: Convert angles to radians and compute axis directions
    PA = np.deg2rad(PA_deg)
    inc = np.deg2rad(inc_deg)

    # Major axis direction (line of nodes) in sky plane
    u_major = np.array([np.sin(PA), np.cos(PA), 0.0])
    u_major = u_major / np.linalg.norm(u_major)

    # Step 2: Apply Rodrigues rotation formula
    # Rotate the face-on normal (0,0,1) around the major axis by inclination angle
    n0 = np.array([0.0, 0.0, 1.0])  # Face-on: pointing toward observer
    k = u_major  # Rotation axis
    # Rodrigues formula: n = n0*cos(θ) + (k×n0)*sin(θ) + k(k·n0)(1-cos(θ))
    n = (
        n0 * np.cos(inc)
        + np.cross(k, n0) * np.sin(inc)
        + k * np.dot(k, n0) * (1.0 - np.cos(inc))
    )

    # Step 3: Apply tilt_sign to flip near/far convention if needed
    # Minor axis direction (perpendicular to major in sky plane)
    u_minor = np.array([np.cos(PA), -np.sin(PA), 0.0])
    u_minor = u_minor / np.linalg.norm(u_minor)

    # Reflection: flip the component of n along minor axis
    if tilt_sign < 0:
        n = n - 2.0 * np.dot(n, u_minor) * u_minor

    # Step 4: Normalize to unit vector
    n = n / np.linalg.norm(n)
    return n


def add_near_far_patches(ax, ellipse_xy, PA_deg, tilt_sign=+1, alpha=0.12):
    """
    Shade the near and far halves of the disk with different opacity.
    This helps visualize which parts of the disk are closer/farther from observer.

    Method: Split the ellipse along the major axis and shade each half differently.
    "near" side: lighter shading (white)
    "far" side: darker shading (black)
    """
    # Step 1: Validate and prepare ellipse points
    ellipse_xy = np.asarray(ellipse_xy)
    if ellipse_xy.ndim != 2 or ellipse_xy.shape[1] != 2:
        raise ValueError("ellipse_xy must be (N,2) array of ellipse points")

    # Step 2: Define axis directions
    PA = np.deg2rad(PA_deg)
    u_major = np.array([np.sin(PA), np.cos(PA)])  # Major axis direction
    u_minor = np.array([np.cos(PA), -np.sin(PA)])  # Minor axis direction (+y' in sky)

    poly = ellipse_xy

    # Step 3: Helper function to clip polygon against a half-plane
    def clip_halfplane(poly_pts, normal, keep_positive=True):
        """
        Sutherland-Hodgman clipping: clip polygon to half-plane defined by normal vector.
        Keeps points where (point · normal) >= 0 (or <= 0 if keep_positive=False).
        """
        if len(poly_pts) == 0:
            return poly_pts
        out = []
        # Iterate through each edge of the polygon
        for i in range(len(poly_pts)):
            A = poly_pts[i]
            B = poly_pts[(i + 1) % len(poly_pts)]
            fa = np.dot(A, normal)  # Signed distance of A to the dividing line
            fb = np.dot(B, normal)  # Signed distance of B to the dividing line
            if not keep_positive:
                fa, fb = -fa, -fb

            Ain = fa >= 0  # Is A inside the half-plane?
            Bin = fb >= 0  # Is B inside the half-plane?

            if Ain and Bin:
                # Both inside: keep B
                out.append(B)
            elif Ain and (not Bin):
                # A inside, B outside: add intersection point
                t = fa / (fa - fb)
                out.append(A + t * (B - A))
            elif (not Ain) and Bin:
                # A outside, B inside: add intersection and B
                t = fa / (fa - fb)
                out.append(A + t * (B - A))
                out.append(B)
        return np.array(out)

    # Step 4: Clip ellipse into near and far halves
    normal = u_minor * tilt_sign  # Dividing line: along major axis
    near_poly = clip_halfplane(poly.copy(), normal, keep_positive=True)  # +y' side
    far_poly = clip_halfplane(poly.copy(), normal, keep_positive=False)  # -y' side

    # Step 5: Create and add shaded patches
    near_patch = Polygon(
        near_poly, closed=True, facecolor="white", edgecolor="none", alpha=alpha
    )
    far_patch = Polygon(
        far_poly, closed=True, facecolor="black", edgecolor="none", alpha=alpha
    )
    ax.add_patch(far_patch)  # Add far patch first (background)
    ax.add_patch(near_patch)  # Add near patch on top (foreground)

    # Step 6: Add text labels for "near" and "far" regions
    rmax = np.max(np.hypot(ellipse_xy[:, 0], ellipse_xy[:, 1]))
    label_r = 0.65 * rmax  # Place labels at 65% of disk radius
    near_pos = (u_minor * tilt_sign) * label_r  # Near label at +y' side
    far_pos = -(u_minor * tilt_sign) * label_r  # Far label at -y' side
    near_label = ax.text(near_pos[0], near_pos[1], "near", ha="center", va="center")
    far_label = ax.text(far_pos[0], far_pos[1], "far", ha="center", va="center")
    return [near_patch, far_patch, near_label, far_label]


# ============================
# MAIN ANIMATION FUNCTION
# ============================
# This is the core function that creates the animated visualization.
# It shows how the observed velocity field changes as the disk inclination varies.
# The animation displays three different rotation curve models side-by-side.


def animate_vlos_with_maps(
    PA_deg=45.0,  # Position angle of disk major axis (deg from north to east)
    y0_sky=2.0,  # Y-position of observation slit in sky coordinates
    x_extent=25.0,  # Extent of viewing area in x-direction (kpc)
    y_extent=25.0,  # Extent of viewing area in y-direction (kpc)
    nx_map=250,  # Number of grid points in x for velocity map
    ny_map=250,  # Number of grid points in y for velocity map
    nx_slit=300,  # Number of sample points along slit
    inc_min=5.0,  # Minimum inclination angle (degrees)
    inc_max=85.0,  # Maximum inclination angle (degrees)
    nframes=100,  # Number of animation frames
    vsys=0.0,  # Systemic velocity (km/s)
    disk_radius=20.0,  # Radius of disk (kpc)
    handedness="right",  # Rotation direction: "right"(CCW) or "left"(CW)
    n_spirals=2,  # Number of spiral arms
    spiral_pitch_deg=20.0,  # Pitch angle of spiral arms (degrees)
    spiral_turns=1.3,  # Number of spiral turns
    fps=20,  # Frames per second for output video
    save_path=None,  # Path to save output: "demo.mp4" or "demo.gif"
):
    # SETUP: Create coordinate grids and define models
    # ===============================================

    # Step 1: Create 2D grid for velocity maps
    xs = np.linspace(-x_extent, x_extent, nx_map)  # X-axis points
    ys = np.linspace(-y_extent, y_extent, ny_map)  # Y-axis points
    X, Y = np.meshgrid(xs, ys)  # 2D mesh grid

    # Step 2: Create 1D array for slit observation
    x_slit = np.linspace(-x_extent, x_extent, nx_slit)  # Slit extends in x-direction

    # Step 3: Define three rotation curve models to compare
    # We'll show declining, flat, and rising rotation curves side-by-side
    models = [
        ("s_out = -6", lambda R: rc_declining(R, Vc=150.0, Rt=2.0, s_out=-6.0)),
        ("s_out = 0", lambda R: rc_flat(R, Vc=150.0, Rt=2.0)),
        ("s_out = +6", lambda R: rc_rising(R, Vc=150.0, Rt=2.0, s_out=6.0)),
    ]

    # FIGURE SETUP: Create subplot layout
    # ====================================

    # Step 4: Create figure with 2 rows × 3 columns layout
    # Top row: slit velocity plots
    # Bottom row: 2D velocity maps
    fig = plt.figure(figsize=(15, 8.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.1], wspace=0.28, hspace=0.25)

    # Step 5: Create axes for each subplot
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]  # Top row: 1D slit data
    map_axes = [fig.add_subplot(gs[1, i]) for i in range(3)]  # Bottom row: 2D maps

    # Step 6: Configure the 1D slit observation plots (top row)
    curve_lines = []
    for ax, (name, _) in zip(axes, models):
        ax.set_title(name)  # Model name as title
        ax.set_xlabel("x along slit (+east)")  # X-axis: position along slit
        ax.axhline(0.0, linestyle="--", linewidth=1)  # Reference line at zero velocity
        ax.grid(True, alpha=0.3)  # Add grid for readability
        (ln,) = ax.plot([], [], linewidth=2)  # Create empty line to be updated
        curve_lines.append(ln)  # Store line for animation updates
    axes[0].set_ylabel(r"$v_{\rm los}$ (km/s)")  # Velocity label on leftmost plot

    # Step 7: Set up color mapping for velocity maps
    extent = (-x_extent, x_extent, -y_extent, y_extent)  # Map extent in sky coords
    cmap = plt.get_cmap(
        "bwr"
    ).copy()  # Blue-White-Red colormap: blue=negative, red=positive
    cmap.set_bad(color="none")  # Make NaN values transparent (outside disk)

    # Step 8: Initialize lists to store all animated elements
    map_ims = []  # 2D velocity map images
    map_cbs = []  # Colorbars
    slit_lines = []  # Horizontal slit lines on maps
    maj_lines = []  # Major axis reference lines
    min_lines = []  # Minor axis reference lines
    disk_outlines = []  # Disk boundary ellipses
    near_far_artists_list = []  # Near/far shading patches and labels
    ang_arrows = []  # Angular momentum arrows
    ang_labels = []  # Angular momentum labels
    rot_arrows = []  # Rotation direction arrows on disk edge
    spiral_lines_list = []  # Spiral arm lines

    # Step 9: Pre-compute geometric quantities
    PA = np.deg2rad(PA_deg)  # Position angle in radians
    u_major = np.array([np.sin(PA), np.cos(PA)])  # Major axis unit vector
    u_minor = np.array([np.cos(PA), -np.sin(PA)])  # Minor axis unit vector
    L = 0.95 * min(x_extent, y_extent)  # Length of reference lines

    # Step 10: Configure all 2D velocity map subplots (bottom row)
    for ax_map, (name, _) in zip(map_axes, models):
        ax_map.set_title(f"{name}: 2D $v_{{los}}$ map")  # Subplot title
        ax_map.set_xlabel("x (+east)")  # Sky coordinate labels
        ax_map.set_ylabel("y (+north)")

        # Create empty velocity map (will be updated in animation)
        v0 = np.zeros_like(X)
        im = ax_map.imshow(v0, origin="lower", extent=extent, aspect="equal", cmap=cmap)
        cb = fig.colorbar(im, ax=ax_map, fraction=0.048, pad=0.03)  # Add colorbar
        cb.set_label(r"$v_{\rm los}$ (km/s)")

        # Reference lines on map
        (slit_line,) = ax_map.plot(
            [-x_extent, x_extent], [y0_sky, y0_sky], linewidth=2
        )  # Slit position
        (maj_line,) = ax_map.plot(
            [-L * u_major[0], L * u_major[0]],
            [-L * u_major[1], L * u_major[1]],
            linestyle="--",
            linewidth=1,
        )  # Major axis
        (min_line,) = ax_map.plot(
            [-L * u_minor[0], L * u_minor[0]],
            [-L * u_minor[1], L * u_minor[1]],
            linestyle=":",
            linewidth=1,
        )  # Minor axis
        (disk_outline,) = ax_map.plot(
            [], [], color="k", linewidth=1.2
        )  # Disk edge (ellipse)

        # Initialize animation elements
        near_far_artists = []  # Will hold patches and labels for near/far shading
        ang_arrow = None  # Angular momentum direction arrow
        ang_label = ax_map.text(
            0.0, 0.0, "", ha="left", va="bottom"
        )  # Label for L vector

        rot_arrow = None  # Rotation direction arrow on disk edge
        spiral_lines = []  # Spiral arm lines
        for _ in range(n_spirals):
            (ln,) = ax_map.plot([], [], color="k", linewidth=1.0, alpha=0.6)
            spiral_lines.append(ln)

        # Store references for animation updates
        map_ims.append(im)
        map_cbs.append(cb)
        slit_lines.append(slit_line)
        maj_lines.append(maj_line)
        min_lines.append(min_line)
        disk_outlines.append(disk_outline)
        near_far_artists_list.append(near_far_artists)
        ang_arrows.append(ang_arrow)
        ang_labels.append(ang_label)
        rot_arrows.append(rot_arrow)
        spiral_lines_list.append(spiral_lines)

    # Step 11: Create info text for bottom of figure
    info_text = fig.text(
        0.5, 0.02, "", ha="center"
    )  # Will display animation parameters

    # Step 12: Generate inclination angles for animation frames
    incs = np.linspace(inc_min, inc_max, nframes)  # Angle sequence to animate through

    # Step 13: Set color and axis limits for all plots
    vmax = 200.0  # Velocity limits: ±200 km/s
    for ax in axes:
        ax.set_xlim(-x_extent, x_extent)  # X-axis: position along slit
        ax.set_ylim(-vmax, vmax)  # Y-axis: velocity
    for im in map_ims:
        im.set_clim(-vmax, vmax)  # Colormap limits for velocity maps

    # ANIMATION HELPER FUNCTIONS
    # ===========================

    def refresh_near_far(ax_map, idx, tilt_sign, ellipse_xy):
        """
        Remove old near/far patches and create new ones at the current inclination.
        This function is called each frame to update the shading pattern.
        """
        # Remove old patches and labels
        for artist in near_far_artists_list[idx]:
            if artist.axes is ax_map:
                artist.remove()
        # Add new patches for current inclination
        near_far_artists_list[idx] = add_near_far_patches(
            ax_map, ellipse_xy, PA_deg=PA_deg, tilt_sign=tilt_sign, alpha=0.10
        )

    def init():
        """
        Initialize animation: clear all plot elements.
        Called once before animation starts.
        """
        for ln in curve_lines:
            ln.set_data([], [])  # Clear 1D velocity curves
        for im in map_ims:
            im.set_data(np.zeros_like(X))  # Clear 2D velocity maps
        info_text.set_text("")  # Clear info text
        for label in ang_labels:
            label.set_position((0.0, 0.0))  # Reset label positions
        for outline in disk_outlines:
            outline.set_data([], [])  # Clear disk outlines
        for spirals in spiral_lines_list:
            for ln in spirals:
                ln.set_data([], [])  # Clear spiral arms
        # Return all artists that need updating
        artists = (
            curve_lines
            + map_ims
            + slit_lines
            + maj_lines
            + min_lines
            + disk_outlines
            + ang_labels
            + [info_text]
        )
        return artists

    def update(frame):
        """
        Update all plot elements for the current frame.
        Called for each frame of the animation.
        """
        # Step 1: Get inclination angle for this frame
        inc_deg = float(incs[frame])

        # Step 2: Determine sign conventions based on inclination
        # tilt_sign determines which side of disk is "near"
        tilt_sign = +1 if inc_deg >= 0 else -1
        # arrow_sign flips direction of angular momentum arrow for visualization
        arrow_sign = -1 if inc_deg >= 0 else 1

        # Step 3: Apply handedness to rotation direction
        hand = str(handedness).lower()
        # hand_sign applies user's chosen rotation direction to model
        hand_sign = 1.0 if hand == "right" else -1.0

        # Step 4: Update 1D slit velocity curves (top row)
        for (name, vrot_func), ln in zip(models, curve_lines):
            # Apply handedness to rotation curve
            vrot_eff = lambda R, f=vrot_func: hand_sign * f(R)
            # Compute vlos along the horizontal slit
            vlos1d, _, _, _ = vlos_along_horizontal_slit(
                x_slit,
                y0_sky,
                PA_deg,
                inc_deg,
                vrot_eff,
                vsys=vsys,
                tilt_sign=tilt_sign,
            )
            ln.set_data(x_slit, vlos1d)  # Update line plot

        # Step 5: Update 2D velocity maps and all associated elements (bottom row)
        for idx, (ax_map, (name, vrot_func)) in enumerate(zip(map_axes, models)):
            # Compute 2D velocity map for this model and inclination
            vrot_eff = lambda R, f=vrot_func: hand_sign * f(R)  # Apply handedness
            v2d, R2d, _, _ = vlos_map(
                X, Y, PA_deg, inc_deg, vrot_eff, vsys=vsys, tilt_sign=tilt_sign
            )
            # Mask out regions outside the disk
            v2d = np.where(R2d <= disk_radius, v2d, np.nan)
            map_ims[idx].set_data(v2d)  # Update velocity map image

            # Update disk outline (ellipse)
            xe, ye = disk_outline_sky(PA_deg, inc_deg, disk_radius)
            disk_outlines[idx].set_data(xe, ye)
            ellipse_xy = np.column_stack([xe, ye])

            # Update near/far shading based on current inclination
            refresh_near_far(ax_map, idx, tilt_sign, ellipse_xy)

            # Update angular momentum vector (L arrow)
            # Points in direction of disk normal (rotation axis)
            nvec = disk_normal_vector(PA_deg, inc_deg, tilt_sign=tilt_sign)
            nx, ny, nz = nvec
            aL = 0.55 * min(x_extent, y_extent)  # Arrow length
            dx, dy = arrow_sign * nx * aL, arrow_sign * ny * aL

            # Remove old arrow and create new one
            if ang_arrows[idx] is not None and ang_arrows[idx].axes is ax_map:
                ang_arrows[idx].remove()
            ang_arrows[idx] = ax_map.arrow(
                0.0,
                0.0,
                dx,
                dy,
                width=0.0,
                length_includes_head=True,
                head_width=0.9,
                head_length=1.2,
            )
            # Update L label position at arrow tip
            ang_labels[idx].set_position((dx, dy))

            # Update rotation direction arrow on disk edge
            (x0, y0), (x1, y1) = rotation_arrow_on_ellipse(
                PA_deg,
                inc_deg,
                disk_radius,
                handedness=handedness,
                theta0=np.deg2rad(40.0),
                frac=0.18,
            )
            # Remove old arrow and create new one
            if rot_arrows[idx] is not None and rot_arrows[idx].axes is ax_map:
                rot_arrows[idx].remove()
            rot_arrows[idx] = FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="->",
                mutation_scale=12,
                linewidth=1.2,
                color="k",
            )
            ax_map.add_patch(rot_arrows[idx])

            # Update spiral arms
            for k, ln in enumerate(spiral_lines_list[idx]):
                phase = 2.0 * np.pi * k / max(n_spirals, 1)  # Offset multiple arms
                xs, ys = trailing_spiral_xy(
                    PA_deg,
                    inc_deg,
                    disk_radius,
                    handedness=handedness,
                    pitch_deg=spiral_pitch_deg,
                    turns=spiral_turns,
                    theta_offset=phase,
                )
                ln.set_data(xs, ys)  # Update spiral line

        # Step 6: Update info text at bottom showing current parameters
        info_text.set_text(
            f"V(r) = Vc·tanh(r/Rt) + s_out·r  |  PA={PA_deg:.1f}°, slit y=+{y0_sky:.2f}, i={inc_deg:.1f}°, handedness={hand}"
        )

        # Step 7: Return all modified artists for animation update
        artists = (
            curve_lines
            + map_ims
            + slit_lines
            + maj_lines
            + min_lines
            + disk_outlines
            + ang_arrows
            + ang_labels
            + rot_arrows
            + [info_text]
        )
        for spirals in spiral_lines_list:
            artists += spirals
        return artists

    # CREATE AND RUN ANIMATION
    # ========================

    # Step 8: Create animation object
    anim = FuncAnimation(fig, update, frames=nframes, init_func=init, blit=False)

    # Step 9: Adjust layout to make room for info text
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])

    # Step 10: Save animation if path is provided
    if save_path is not None:
        if save_path.lower().endswith(".mp4"):
            anim.save(save_path, fps=fps, dpi=150)  # Save as MP4 video
        elif save_path.lower().endswith(".gif"):
            anim.save(save_path, fps=fps, dpi=150)  # Save as animated GIF
        else:
            raise ValueError("save_path must end with .mp4 or .gif")

    # Step 11: Display animation
    plt.show()
    return anim


# ============================
# MAIN EXECUTION
# ============================
# Run the animation with specific parameters when script is executed directly.

if __name__ == "__main__":
    # Example 1: Counter-clockwise rotating disk (viewed from above)
    # Position angle: 155° (NW-SE major axis)
    # Inclination varies from -85° (near edge-on, disk tilted one way)
    #            to +85° (near edge-on, disk tilted opposite way)
    # Handedness: "left" = clockwise motion (from above)
    animate_vlos_with_maps(
        PA_deg=155.0,  # Major axis orientation
        y0_sky=2.0,  # Observation slit at y = +2 kpc (north of center)
        x_extent=25.0,  # Map extends ±25 kpc in x
        y_extent=25.0,  # Map extends ±25 kpc in y
        inc_min=-85.0,  # Start at high inclination (one direction)
        inc_max=85.0,  # End at high inclination (opposite direction)
        nframes=100,  # 100 frames creates smooth animation
        disk_radius=20.0,  # Disk has 20 kpc radius
        handedness="left",  # Rotation direction (left=CW viewed from above)
        n_spirals=2,  # Draw 2 spiral arms
        spiral_pitch_deg=18.0,  # Spiral pitch angle
        spiral_turns=1.4,  # Spiral spans 1.4 rotations
        save_path="demo_left.gif",  # Save output as animated GIF
    )

    # ALTERNATIVE EXAMPLE (commented out):
    # Uncomment to run this configuration instead (right-handed/CCW rotation)
    # animate_vlos_with_maps(
    #     PA_deg=135.0,          # Different major axis orientation (NE-SW)
    #     y0_sky=2.0,            # Same slit position
    #     x_extent=25.0,
    #     y_extent=25.0,
    #     inc_min=-85.0,
    #     inc_max=85.0,
    #     nframes=100,
    #     disk_radius=20.0,
    #     handedness="right",    # Counter-clockwise rotation (viewed from above)
    #     n_spirals=2,
    #     spiral_pitch_deg=18.0,
    #     spiral_turns=1.4,
    #     save_path="demo_right.gif",
    # )
