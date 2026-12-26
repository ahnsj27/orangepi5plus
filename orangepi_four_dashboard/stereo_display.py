"""Mirror display copies together; preserve stereo inference and calibration coordinates."""
from types import SimpleNamespace


def prepare_display(rgb, depth, disparity, gray, detections, color, mirror=True):
    def image(value):
        if value is None:
            return None
        return value[:, ::-1].copy() if mirror else value.copy()

    width=rgb.shape[1]
    boxes=[]
    for x1,y1,x2,y2,score in detections:
        if mirror:
            x1,x2=max(0,width-1-x2),min(width-1,width-1-x1)
        boxes.append((x1,y1,x2,y2,score))
    return SimpleNamespace(rgb=image(rgb),depth=image(depth),disparity=image(disparity),
                           gray=image(gray),color=image(color),detections=boxes)
