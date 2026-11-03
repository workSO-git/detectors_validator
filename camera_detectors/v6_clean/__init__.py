"""
v6_clean — Camera ROI Detection, Version 6 Ultra (clean / denormalized).

Usage:
    from v6_clean import detect_camera_rois, VideoCameraDetector, CameraRegion
"""

from .camera_roi_detector import (
    CameraRegion,
    detect_camera_rois,
    VideoCameraDetector,
)

__all__ = ["CameraRegion", "detect_camera_rois", "VideoCameraDetector"]
