from enum import IntEnum


class Joint(IntEnum):
    NOSE = 0
    L_EYE = 1
    R_EYE = 2
    L_EAR = 3
    R_EAR = 4
    L_SHOULDER = 5
    R_SHOULDER = 6
    L_ELBOW = 7
    R_ELBOW = 8
    L_WRIST = 9
    R_WRIST = 10
    L_HIP = 11
    R_HIP = 12
    L_KNEE = 13
    R_KNEE = 14
    L_ANKLE = 15
    R_ANKLE = 16


NUM_JOINTS = len(Joint)  # 17
NUM_CHANNELS = 3  # x, y, confidence

TORSO_CORE: tuple[Joint, ...] = (
    Joint.L_SHOULDER,
    Joint.R_SHOULDER,
    Joint.L_HIP,
    Joint.R_HIP,
)

LEFT_RIGHT_PAIRS: tuple[tuple[Joint, Joint], ...] = (
    (Joint.L_EYE, Joint.R_EYE),
    (Joint.L_EAR, Joint.R_EAR),
    (Joint.L_SHOULDER, Joint.R_SHOULDER),
    (Joint.L_ELBOW, Joint.R_ELBOW),
    (Joint.L_WRIST, Joint.R_WRIST),
    (Joint.L_HIP, Joint.R_HIP),
    (Joint.L_KNEE, Joint.R_KNEE),
    (Joint.L_ANKLE, Joint.R_ANKLE),
)

COCO_EDGES: tuple[tuple[Joint, Joint], ...] = (
    # Head
    (Joint.NOSE, Joint.L_EYE),
    (Joint.NOSE, Joint.R_EYE),
    (Joint.L_EYE, Joint.L_EAR),
    (Joint.R_EYE, Joint.R_EAR),
    (Joint.NOSE, Joint.L_SHOULDER),
    (Joint.NOSE, Joint.R_SHOULDER),
    # Torso
    (Joint.L_SHOULDER, Joint.R_SHOULDER),
    (Joint.L_SHOULDER, Joint.L_HIP),
    (Joint.R_SHOULDER, Joint.R_HIP),
    (Joint.L_HIP, Joint.R_HIP),
    # Arms
    (Joint.L_SHOULDER, Joint.L_ELBOW),
    (Joint.L_ELBOW, Joint.L_WRIST),
    (Joint.R_SHOULDER, Joint.R_ELBOW),
    (Joint.R_ELBOW, Joint.R_WRIST),
    # Legs
    (Joint.L_HIP, Joint.L_KNEE),
    (Joint.L_KNEE, Joint.L_ANKLE),
    (Joint.R_HIP, Joint.R_KNEE),
    (Joint.R_KNEE, Joint.R_ANKLE),
)
