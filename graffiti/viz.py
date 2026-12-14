"""Image overlays that show where a prediction is right and wrong. Used by the contact sheets and the frame plots."""
import cv2
import numpy as np


def error_overlay(img, pred, gt, alpha=0.55):
    """Tint the image by how each pixel was predicted: correct in green, false alarms in red, misses in blue."""
    out = img.copy()
    for m, color, a in ((pred & gt, (40, 200, 40), 0.25), (pred & ~gt, (255, 30, 30), alpha), (~pred & gt, (30, 90, 255), alpha)):
        out[m] = ((1 - a) * out[m] + a * np.array(color)).astype(np.uint8)
    return out


def outline(img, mask, color, width=2):
    """Draw the outer contour of a bool mask on img in place."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, color, width)
    return img


def overlay(img_rgb, pred, gt, marking, car):
    """The error overlay, plus the labeled markings outlined in yellow and the car outlined in white."""
    out = error_overlay(img_rgb, pred, gt)
    outline(out, marking, (255, 230, 0))
    outline(out, car, (255, 255, 255))
    return out


def densest_error_window(pred, gt, win=(300, 480)):
    """The window (y0, y1, x0, x1) of size `win` with the most wrong pixels, for zooming in on a frame's errors."""
    h, w = gt.shape; wh, ww = min(win[0], h), min(win[1], w)
    err = pred ^ gt
    dens = cv2.blur(err.astype(np.float32), (ww, wh), borderType=cv2.BORDER_CONSTANT)
    cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
    # A long thin strip of errors scores the same anywhere along it, so recenter on the wrong pixels in the window
    y0, x0 = int(np.clip(cy - wh // 2, 0, h - wh)), int(np.clip(cx - ww // 2, 0, w - ww))
    ys, xs = np.nonzero(err[y0:y0 + wh, x0:x0 + ww])
    if len(ys):
        cy, cx = y0 + int(np.median(ys)), x0 + int(np.median(xs))
        y0, x0 = int(np.clip(cy - wh // 2, 0, h - wh)), int(np.clip(cx - ww // 2, 0, w - ww))
    return y0, y0 + wh, x0, x0 + ww
