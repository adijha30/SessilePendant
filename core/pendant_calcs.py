"""
core.pendant_calcs
==================

Pendant-drop image utility: sub-pixel contour extraction.
"""

import cv2
import numpy as np
import pandas as pd

from core.image_processing import subpixel_refine_edges
from core.physics_calcs import yl_profile

def extract_pendant_edges(img, use_subpixel=True):
    """Threshold → external contour → per-row (left_x, right_x) DataFrame."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(blurred, 0, 255,
                          cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    if not use_subpixel:
        bw = cv2.dilate(bw, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    main_contour = max(contours, key=cv2.contourArea).squeeze()

    # Handle 1D edge case
    if main_contour.ndim == 1:
        main_contour = np.expand_dims(main_contour, axis=0)

    cdf = pd.DataFrame(main_contour, columns=['x', 'y'])
    edges = (cdf.groupby('y')['x']
                .agg(['min', 'max'])
                .rename(columns={'min': 'left_x', 'max': 'right_x'})
                .sort_index()
                .reset_index())

    if use_subpixel:
        edges = subpixel_refine_edges(blurred, edges)

    return edges.reset_index(drop=True)


def draw_pendant_results(img, edges_df, baseline_y, results):
    """
    Draws the detected contours, baseline, and physics curves onto the image
    for exporting. Mimics the exact colors and lines of the Qt GUI.
    NO text/data is rendered onto the image.
    """
    final_img = img.copy()

    # 1. Baseline (Green: 0, 220, 80 -> BGR: 80, 220, 0)
    cv2.line(final_img, (0, int(baseline_y)), (img.shape[1], int(baseline_y)), (80, 220, 0), 1)

    if not results or not results.get('fit_success'):
        # If no physics results, just draw the basic contours if available
        use_edges = edges_df[edges_df['y'] >= baseline_y]
        ys = use_edges['y'].to_numpy()
        lxs = use_edges['left_x'].to_numpy()
        rxs = use_edges['right_x'].to_numpy()
        if len(ys) > 0:
            pts_l = np.column_stack((lxs, ys)).astype(np.int32)
            pts_r = np.column_stack((rxs, ys)).astype(np.int32)
            cv2.polylines(final_img, [pts_l], False, (255, 200, 100), 1)
            cv2.polylines(final_img, [pts_r], False, (255, 200, 100), 1)
        return final_img, lxs, rxs, ys

    # Use the smoothed/filtered arrays from the physics results
    ys = results.get('ys_use', [])
    lxs = results.get('lxs', [])
    rxs = results.get('rxs', [])

    # 2. Contours (Light Blue: 100, 200, 255 -> BGR: 255, 200, 100)
    if len(ys) > 0:
        pts_l = np.column_stack((lxs, ys)).astype(np.int32)
        pts_r = np.column_stack((rxs, ys)).astype(np.int32)
        cv2.polylines(final_img, [pts_l], False, (255, 200, 100), 1)
        cv2.polylines(final_img, [pts_r], False, (255, 200, 100), 1)

    beta = results.get('beta', 0)
    R0 = results.get('R0_px', 0)
    ax = results.get('x_axis_fit', 0)
    ay = results.get('y_apex_fit', 0)

    # 3. Fitted YL Curve (Pink: 255, 110, 220 -> BGR: 220, 110, 255)
    _, xn, zn, _ = yl_profile(beta, n=700)
    xr = ax + xn * R0
    xl = ax - xn * R0
    yt = ay - zn * R0
    mask = (yt >= baseline_y - 2) & (yt <= ay + 2)
    if mask.sum() > 2:
        pts_fit_r = np.column_stack((xr[mask], yt[mask])).astype(np.int32)
        pts_fit_l = np.column_stack((xl[mask], yt[mask])).astype(np.int32)
        cv2.polylines(final_img, [pts_fit_r], False, (220, 110, 255), 1)
        cv2.polylines(final_img, [pts_fit_l], False, (220, 110, 255), 1)

    # 4. Osculating Circle (Yellow-Orange: 255, 200, 80 -> BGR: 80, 200, 255)
    cy = ay - R0
    cv2.circle(final_img, (int(ax), int(cy)), int(R0), (80, 200, 255), 1)

    # 5. Axis of Symmetry Midline (Light Green: 90, 255, 140 -> BGR: 140, 255, 90)
    cv2.line(final_img, (int(ax), int(baseline_y)), (int(ax), int(ay) + 10), (140, 255, 90), 1)

    # 6. Apex Crosshair (Yellow: 255, 235, 80 -> BGR: 80, 235, 255)
    ch_len = 7
    cv2.line(final_img, (int(ax) - ch_len, int(ay)), (int(ax) + ch_len, int(ay)), (80, 235, 255), 1)
    cv2.line(final_img, (int(ax), int(ay) - ch_len), (int(ax), int(ay) + ch_len), (80, 235, 255), 1)

    return final_img, lxs, rxs, ys