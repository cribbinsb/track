"""Boxes and points in normalised [0,1] xyxy coordinates."""


def clip01(x):
    if x<0:
        return 0
    if x>1:
        return 1
    return x


def unmap_roi_point(roi, pt):
    ret=[roi[0]+pt[0]*(roi[2]-roi[0]),
         roi[1]+pt[1]*(roi[3]-roi[1])]
    return ret


def unmap_roi_box(roi, box):
    ret=[roi[0]+box[0]*(roi[2]-roi[0]),
         roi[1]+box[1]*(roi[3]-roi[1]),
         roi[0]+box[2]*(roi[2]-roi[0]),
         roi[1]+box[3]*(roi[3]-roi[1])]
    return ret


def box_a(b1):
    """
    Return area of box
    """
    return (b1[3]-b1[1])*(b1[2]-b1[0])


def box_iou(b1, b2):
    """
    Compute IoU between two boxes in [x1, y1, x2, y2] format.
    """
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])

    iw = x2 - x1
    ih = y2 - y1
    if iw <= 0 or ih <= 0:
        return 0.0

    inter_area = iw * ih
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union_area = area1 + area2 - inter_area + 1e-7

    return inter_area / union_area


def point_in_box(pt, box):
    if pt[0]<box[0] or pt[0]>box[2]:
        return None
    if pt[1]<box[1] or pt[1]>box[3]:
        return None
    d=abs(pt[0]-0.5*(box[0]+box[2]))
    d+=abs(pt[1]-0.5*(box[1]+box[3]))
    return d


def interpolate2(x, y, f):
    """Linear interpolation: (1-f)*x + f*y. Supports scalar or list; returns new value(s)."""
    if isinstance(x, (float, int)) and isinstance(y, (float, int)):
        return (1.0 - f) * x + f * y
    if isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            raise ValueError("x and y lists must have the same length")
        return [(1.0 - f) * x[i] + f * y[i] for i in range(len(x))]
    raise TypeError("interpolate2: x and y must be numeric or lists of same length")
