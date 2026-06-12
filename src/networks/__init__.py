"""Network metadata and loaders."""

from src.networks.goldyolo_l import SPEC as GOLDYOLO_L
from src.networks.yolov9c import SPEC as YOLOV9C
from src.networks.yolov10m import SPEC as YOLOV10M
from src.networks.yolov11m import SPEC as YOLOV11M

NETWORK_SPECS = {
    YOLOV9C.name: YOLOV9C,
    YOLOV10M.name: YOLOV10M,
    YOLOV11M.name: YOLOV11M,
    GOLDYOLO_L.name: GOLDYOLO_L,
}

__all__ = ["NETWORK_SPECS", "YOLOV9C", "YOLOV10M", "YOLOV11M", "GOLDYOLO_L"]
