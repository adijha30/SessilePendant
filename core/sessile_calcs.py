import cv2
import numpy as np


def define_circle_from_three_points(p1, p2, p3):
    p1, p2, p3 = np.array(p1, dtype=float), np.array(p2, dtype=float), np.array(p3, dtype=float)
    temp = p2[0] * p2[0] + p2[1] * p2[1]
    bc = (p1[0] * p1[0] + p1[1] * p1[1] - temp) / 2.0
    cd = (temp - p3[0] * p3[0] - p3[1] * p3[1]) / 2.0
    det = (p1[0] - p2[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p2[1])

    if abs(det) < 1.0e-12:
        return None, None

    cx = (bc * (p2[1] - p3[1]) - cd * (p1[1] - p2[1])) / det
    cy = ((p1[0] - p2[0]) * cd - (p2[0] - p3[0]) * bc) / det
    radius = np.sqrt((cx - p1[0]) ** 2 + (cy - p1[1]) ** 2)
    return (float(cx), float(cy)), float(radius)


def _angle_between_vectors_deg(v1, v2):
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return np.nan
    cosang = np.dot(v1, v2) / (n1 * n2)
    cosang = np.clip(cosang, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))


def capillary_length(gamma=0.072, rho=1000.0, g=9.81):
    return np.sqrt(gamma / (rho * g))


def bond_number_from_radius_px(radius_px, px_to_m, gamma=0.072, rho=1000.0, g=9.81):
    R_m = float(radius_px) * float(px_to_m)
    lc = capillary_length(gamma, rho, g)
    Bo = (R_m / lc) ** 2
    return Bo, lc, R_m


def disc_volume_above_baseline(contour_pts, m_base, c_base, px_to_m,
                               dh_px=1.0):
    """Disc-integrate the contour as a body of revolution about the
    perpendicular axis through the apex, with discs sliced PARALLEL TO
    THE BASELINE.

    Algorithm
    ---------
    For a baseline ``y = m·x + c`` we work in a rotated coordinate frame
    (h, t):
        h  =  perpendicular height above baseline
              = (m·x + c − y) / sqrt(m² + 1)        (positive ⇒ above)
        t  =  signed coordinate along baseline
              = (x + m·y) / sqrt(m² + 1)

    Bin the (h, t) cloud by ``h`` into slabs of thickness ``dh_px``;
    inside each slab the local diameter is the chord ``t_max − t_min``.
    Bins that happen to fall between contour points are filled by
    linear interpolation against bin index, with the apex anchored to
    chord = 0. Standard left-Riemann disc sum, correctly aligned even
    when the substrate is tilted, and robust to sub-pixel slab
    placement on rotated baselines.

    Returns
    -------
    Volume in microlitres, or None if the input is degenerate.
    """
    if px_to_m is None:
        return None
    pts = np.asarray(contour_pts, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 5:
        return None

    norm = float(np.sqrt(m_base * m_base + 1.0))
    h = (m_base * pts[:, 0] + c_base - pts[:, 1]) / norm
    t = (pts[:, 0] + m_base * pts[:, 1]) / norm

    above = h >= 0.0
    h = h[above]; t = t[above]
    if h.size < 5:
        return None

    h_max = float(h.max())
    if h_max < dh_px:
        return None

    n_bins = max(2, int(np.ceil(h_max / dh_px)))
    edges = np.linspace(0.0, h_max, n_bins + 1)
    bin_idx = np.clip(np.digitize(h, edges) - 1, 0, n_bins - 1)

    chord_per_bin = np.full(n_bins, np.nan)
    for i in range(n_bins):
        sel = bin_idx == i
        if int(sel.sum()) >= 2:
            chord_per_bin[i] = float(t[sel].max() - t[sel].min())

    # Anchor the top bin to 0 (chord must vanish at the apex), then linearly
    # fill any remaining empty bins from their nearest valid neighbours.
    if np.isnan(chord_per_bin[-1]):
        chord_per_bin[-1] = 0.0
    valid = ~np.isnan(chord_per_bin)
    if int(valid.sum()) < 2:
        return None
    idxs = np.arange(n_bins)
    chord_per_bin[~valid] = np.interp(idxs[~valid], idxs[valid], chord_per_bin[valid])
    chord_per_bin = np.maximum(chord_per_bin, 0.0)

    r = 0.5 * chord_per_bin
    dh = float(edges[1] - edges[0])
    vol_px3 = float(np.sum(np.pi * r * r) * dh)
    return vol_px3 * (px_to_m ** 3) * 1e9


def circle_cap_volume_above_baseline(cx, cy, radius_px, m_base, c_base, px_to_m):
    """Volume of the spherical cap of the fitted circle that lies above
    the baseline.

    Geometry
    --------
    Treat the fitted circle as the great-circle of a sphere of radius R
    in the rotated baseline-aligned frame. Let ``d`` be the signed
    perpendicular distance from the sphere's centre to the baseline,
    measured positive on the apex side. Then the cap height (along the
    perpendicular, baseline → top-of-sphere) is

        h_cap  =  clip(R + d, 0, 2R)

    and the cap volume is the standard spherical-cap formula

        V  =  (π · h² / 3) · (3R − h).

    Returns volume in µL, or None if inputs are missing.
    """
    if px_to_m is None or radius_px is None or radius_px <= 0:
        return None

    norm = float(np.sqrt(m_base * m_base + 1.0))
    d_signed_px = (m_base * cx + c_base - cy) / norm   # +ve on apex side

    h_cap_px = float(np.clip(radius_px + d_signed_px, 0.0, 2.0 * radius_px))

    R_m = float(radius_px) * float(px_to_m)
    h_m = h_cap_px * float(px_to_m)
    V_m3 = (np.pi * h_m * h_m / 3.0) * (3.0 * R_m - h_m)
    return V_m3 * 1e9   # m³ → µL


def compute_rms_residual(contour_pts, center, radius, y_min=None, y_max=None):
    pts = np.asarray(contour_pts, dtype=float)
    if y_min is not None:
        mask = pts[:, 1] >= y_min
        pts = pts[mask]
    if y_max is not None:
        mask = pts[:, 1] <= y_max
        pts = pts[mask]

    if pts.size == 0:
        return np.nan, 0

    dists = np.linalg.norm(pts - np.array(center), axis=1)
    residuals = dists - radius
    rms = np.sqrt(np.mean(residuals ** 2))
    return float(rms), pts.shape[0]


def compute_contour_tangent_angle(contour_pts, contact_pt, m_base, c_base, side,
                                  max_radius_px=40.0, n_points=15, min_points=5,
                                  baseline_buffer_px=1.5):
    """
    Local contact angle from the actual extracted contour at the triple line.

    Important
    ---------
    cv2.findContours on the ROI∩above-baseline-masked region traces the
    ENTIRE perimeter of the white drop body, INCLUDING the long horizontal
    stretch along y = baseline (the bottom edge of the mask itself — an
    artefact, not part of the drop). If those baseline-trace points are
    fed into the local PCA, they dominate the principal axis and pull the
    reported tangent toward horizontal. We therefore drop every contour
    point within ``baseline_buffer_px`` of the baseline before picking
    the K nearest.

    PCA replaces ``y = m·x + b`` polyfit because the latter blows up for
    near-vertical contours (i.e. contact angles ≥ 90°).
    """
    pts = np.asarray(contour_pts, dtype=float)
    if pts.size == 0:
        return float('nan'), None, 0

    cx, cy = float(contact_pt[0]), float(contact_pt[1])
    y_base_at_x = m_base * pts[:, 0] + c_base

    # (1) STRICTLY above the baseline — drops the masking artefact.
    strictly_above = pts[:, 1] < y_base_at_x - baseline_buffer_px

    # (2) Within the local neighbourhood.
    d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    near = (d > 0.0) & (d <= max_radius_px)

    valid = strictly_above & near
    cand = pts[valid]
    cand_d = d[valid]

    if cand.shape[0] < min_points:
        return float('nan'), None, int(cand.shape[0])

    # (3) K nearest, anchored by the contact point itself.
    order = np.argsort(cand_d)
    local = cand[order[:n_points]]
    local = np.vstack([[cx, cy], local])

    # (4) PCA — first principal axis is the local tangent direction.
    centroid = local.mean(axis=0)
    centered = local - centroid
    cov = (centered.T @ centered) / max(1, len(local) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    tangent_v = eigvecs[:, -1].astype(float)

    # (5) Orient: tangent must point UP into the drop (y decreasing in image coords).
    if tangent_v[1] > 1e-9:
        tangent_v = -tangent_v
    elif abs(tangent_v[1]) <= 1e-9:
        # Degenerate horizontal tangent: disambiguate by side.
        if side == 'left' and tangent_v[0] < 0:
            tangent_v = -tangent_v
        elif side == 'right' and tangent_v[0] > 0:
            tangent_v = -tangent_v

    # (6) Angle against the baseline-into-liquid vector.
    baseline_vec = (np.array([1.0,  m_base], dtype=float) if side == 'left'
                    else np.array([-1.0, -m_base], dtype=float))

    cosang = float(np.clip(
        np.dot(tangent_v, baseline_vec) /
        (np.linalg.norm(tangent_v) * np.linalg.norm(baseline_vec) + 1e-12),
        -1.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(cosang)))

    return angle_deg, tangent_v, int(len(local))


def analyze_sessile_drop(image_input,
                         baseline_data,
                         roi_poly=None,
                         px_to_m=None,
                         gamma=0.072,
                         rho=1000.0,
                         g=9.81,
                         contact_band_px=5,
                         bo_warn_threshold=0.1,
                         bo_fail_threshold=0.5):
    if isinstance(image_input, str):
        img = cv2.imread(image_input, cv2.IMREAD_COLOR)
    else:
        img = image_input.copy()

    H, W = img.shape[:2]

    # --- 1. PARSE BASELINE ---
    if baseline_data[0] == '1pt':
        m_base = 0.0
        c_base = float(baseline_data[1])
    else:
        x1, y1, x2, y2 = baseline_data[1]
        if x1 == x2: x2 += 1e-5
        m_base = (y2 - y1) / (x2 - x1)
        c_base = y1 - m_base * x1

    # --- 2. IMAGE PROCESSING & DILATION ---
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, binary = cv2.threshold(blurred, 40, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    binary_cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=3)
    binary_inverted = cv2.bitwise_not(binary_cleaned)
    binary_inverted = cv2.dilate(binary_inverted, np.ones((3, 3), np.uint8), iterations=1)

    # --- 3. STRICT ROI & BASELINE MASKING ---
    stencil = np.ones((H, W), dtype=np.uint8) * 255

    if roi_poly is not None:
        stencil = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(stencil, [np.array(roi_poly, dtype=np.int32)], 255)

    X, Y = np.meshgrid(np.arange(W), np.arange(H))
    mask_below = Y > (m_base * X + c_base)
    stencil[mask_below] = 0

    binary_masked = cv2.bitwise_and(binary_inverted, stencil)

    # --- 4. FIND EXACT CONTOUR ---
    contours, _ = cv2.findContours(binary_masked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError("No contours found inside the ROI above the baseline.")

    contour = max(contours, key=cv2.contourArea)
    all_pts = contour[:, 0, :]

    apex_idx = np.argmin(all_pts[:, 1])
    apex_point = tuple(all_pts[apex_idx].tolist())

    # --- 5. FIND CONTACT POINTS ---
    y_line_expected = m_base * all_pts[:, 0] + c_base
    dists = np.abs(all_pts[:, 1] - y_line_expected)
    band_mask = dists <= contact_band_px
    contact_candidates = all_pts[band_mask]

    if contact_candidates.shape[0] < 2:
        contact_candidates = all_pts[dists <= contact_band_px + 5]
        if contact_candidates.shape[0] < 2:
            raise RuntimeError("Could not locate contact points near the baseline.")

    contact_left_x = contact_candidates[np.argmin(contact_candidates[:, 0])][0]
    contact_right_x = contact_candidates[np.argmax(contact_candidates[:, 0])][0]

    contact_left = (contact_left_x, int(m_base * contact_left_x + c_base))
    contact_right = (contact_right_x, int(m_base * contact_right_x + c_base))

    # --- 6. MATH & TANGENTS ---
    (cx, cy), radius = define_circle_from_three_points(apex_point, contact_left, contact_right)
    if radius is None:
        raise RuntimeError("Could not fit final circle.")

    angles_circle = {}
    tangents_circle = {}

    for side, contact_point in [('left', contact_left), ('right', contact_right)]:
        px, py = float(contact_point[0]), float(contact_point[1])
        radial_vector = np.array([px - cx, py - cy], dtype=float)
        tangent_v = np.array([-radial_vector[1], radial_vector[0]], dtype=float)
        if tangent_v[1] > 0: tangent_v = -tangent_v

        baseline_vec = np.array([1.0, m_base]) if side == 'left' else np.array([-1.0, -m_base])
        contact_angle_deg = _angle_between_vectors_deg(tangent_v, baseline_vec)
        angles_circle[side] = float(contact_angle_deg)
        tangents_circle[side] = tangent_v

    # --- LOCAL CONTOUR-TANGENT FIT (PCA) ---
    # Adaptive neighbourhood: ~12% of the drop footprint, capped 20–60 px.
    # That gives a region small enough to capture the genuinely local
    # geometry at the triple line but large enough for stable PCA.
    footprint_px_pre = float(np.hypot(contact_right[0] - contact_left[0],
                                      contact_right[1] - contact_left[1]))
    local_radius_px = float(np.clip(footprint_px_pre * 0.12, 20.0, 60.0))
    n_local_pts     = max(10, int(local_radius_px * 0.5))

    angle_l_c, tang_l_c, n_l_c = compute_contour_tangent_angle(
        all_pts, contact_left, m_base, c_base, 'left',
        max_radius_px=local_radius_px, n_points=n_local_pts)
    angle_r_c, tang_r_c, n_r_c = compute_contour_tangent_angle(
        all_pts, contact_right, m_base, c_base, 'right',
        max_radius_px=local_radius_px, n_points=n_local_pts)

    avg_angle_circle = float(np.nanmean([angles_circle.get('left', np.nan), angles_circle.get('right', np.nan)]))
    avg_angle_contour = float(np.nanmean([angle_l_c, angle_r_c]))

    # --- 7. DIAGNOSTICS & VOLUME ---
    y_min_eval = int(apex_point[1])
    y_max_eval = max(contact_left[1], contact_right[1])
    rms_px, n_pts = compute_rms_residual(all_pts, (cx, cy), radius, y_min=y_min_eval, y_max=y_max_eval)

    vol_contour_uL = None
    vol_cap_uL     = None
    if px_to_m is not None:
        Bo, lc, R_m = bond_number_from_radius_px(radius, px_to_m, gamma=gamma, rho=rho, g=g)
        suitability_msg = "Fail (Gravity)" if Bo >= bo_fail_threshold else "Warn (Gravity)" if Bo >= bo_warn_threshold else "OK"

        vol_contour_uL = disc_volume_above_baseline(all_pts, m_base, c_base, px_to_m)
        vol_cap_uL     = circle_cap_volume_above_baseline(cx, cy, radius, m_base, c_base, px_to_m)
    else:
        Bo, lc, R_m, suitability_msg = None, None, None, "Unknown (no scale)"

    # Compute secondary geometrical data
    cap_height_px = float(abs(c_base - apex_point[1]) / np.sqrt(m_base ** 2 + 1))
    footprint_px = float(np.hypot(contact_right[0] - contact_left[0], contact_right[1] - contact_left[1]))

    # --- 8. EXPORT DATA FOR GUI ---
    return dict(
        contour_pts=all_pts,
        baseline=(m_base, c_base),
        contact_left_px=contact_left,
        contact_right_px=contact_right,
        contact_search_band_px=contact_band_px,
        apex_px=apex_point,
        cap_height_px=cap_height_px,
        footprint_px=footprint_px,

        circle_center=(cx, cy),
        circle_radius_px=radius,
        rms_residual_px=rms_px,
        circle_left_angle_deg=angles_circle.get('left', np.nan),
        circle_right_angle_deg=angles_circle.get('right', np.nan),
        circle_avg_angle_deg=avg_angle_circle,
        circle_angle_asymmetry_deg=abs(angles_circle.get('left', 0) - angles_circle.get('right', 0)),
        circle_tangent_left=tangents_circle.get('left'),
        circle_tangent_right=tangents_circle.get('right'),

        contour_left_angle_deg=angle_l_c,
        contour_right_angle_deg=angle_r_c,
        contour_avg_angle_deg=avg_angle_contour,
        contour_angle_asymmetry_deg=abs(angle_l_c - angle_r_c) if not np.isnan(angle_l_c) else np.nan,
        contour_tangent_left=tang_l_c,
        contour_tangent_right=tang_r_c,
        contour_npts_left=n_l_c,
        contour_npts_right=n_r_c,
        contour_fit_valid=not np.isnan(avg_angle_contour),

        bond_number=Bo,
        capillary_length_m=lc,
        radius_m=R_m,
        volume_contour_uL=vol_contour_uL,
        volume_cap_uL=vol_cap_uL,
        # Back-compat alias: most callers asked for `volume_uL`. We point it
        # at the contour-based result (the more physically faithful one).
        volume_uL=vol_contour_uL,
        suitability=suitability_msg,
    )