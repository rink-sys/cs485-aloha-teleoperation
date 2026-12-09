import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp


# =========================================================
# MODEL
# =========================================================

MODEL_PATH = "holistic_landmarker.task"

MODEL_URL = (
    "https://huggingface.co/"
    "litert-community/MediaPipe-HolisticLandmarker/"
    "resolve/main/holistic_landmarker.task"
)


if not os.path.exists(MODEL_PATH):

    print("Downloading Holistic model...")

    urllib.request.urlretrieve(
        MODEL_URL,
        MODEL_PATH
    )


# =========================================================
# MEDIAPIPE
# =========================================================

BaseOptions = mp.tasks.BaseOptions

HolisticLandmarker = (
    mp.tasks.vision.HolisticLandmarker
)

HolisticLandmarkerOptions = (
    mp.tasks.vision.HolisticLandmarkerOptions
)

RunningMode = (
    mp.tasks.vision.RunningMode
)


options = HolisticLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),

    running_mode=RunningMode.VIDEO,

    min_face_detection_confidence=0.5,

    min_pose_detection_confidence=0.5,

    min_pose_landmarks_confidence=0.5,

    min_hand_landmarks_confidence=0.4,
)


# =========================================================
# LANDMARK IDS
# =========================================================

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

LEFT_ELBOW = 13
RIGHT_ELBOW = 14

LEFT_WRIST = 15
RIGHT_WRIST = 16


HAND_CONNECTIONS = [

    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),

    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),

    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),

    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),

    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),

    (0, 17)
]


# =========================================================
# DRAW ARM
# =========================================================

def draw_arm(
    frame,
    pose,
    side,
    color
):

    if side == "Left":

        ids = [
            LEFT_SHOULDER,
            LEFT_ELBOW,
            LEFT_WRIST
        ]

    else:

        ids = [
            RIGHT_SHOULDER,
            RIGHT_ELBOW,
            RIGHT_WRIST
        ]


    h, w, _ = frame.shape

    points = []


    for idx in ids:

        lm = pose[idx]

        # Frame is mirrored for display
        x = int(
            (1.0 - lm.x) * w
        )

        y = int(
            lm.y * h
        )

        points.append(
            (x, y)
        )


    cv2.line(
        frame,
        points[0],
        points[1],
        color,
        5
    )

    cv2.line(
        frame,
        points[1],
        points[2],
        color,
        5
    )


    for p in points:

        cv2.circle(
            frame,
            p,
            8,
            color,
            -1
        )


    labels = [
        "SHOULDER",
        "ELBOW",
        "WRIST"
    ]


    for p, label in zip(
        points,
        labels
    ):

        cv2.putText(
            frame,
            label,
            (
                p[0] + 8,
                p[1] - 8
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1
        )


# =========================================================
# DRAW HAND
# =========================================================

def draw_hand(
    frame,
    hand,
    side,
    color
):

    if not hand:
        return


    h, w, _ = frame.shape

    points = []


    for lm in hand:

        x = int(
            (1.0 - lm.x) * w
        )

        y = int(
            lm.y * h
        )

        points.append(
            (x, y)
        )


    # Hand skeleton
    for start, end in HAND_CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            color,
            2
        )


    for p in points:

        cv2.circle(
            frame,
            p,
            4,
            color,
            -1
        )


    # Thumb tip = 4
    # Index tip = 8

    thumb = points[4]
    index = points[8]


    cv2.circle(
        frame,
        thumb,
        9,
        (255, 0, 255),
        -1
    )


    cv2.circle(
        frame,
        index,
        9,
        (255, 0, 255),
        -1
    )


    cv2.line(
        frame,
        thumb,
        index,
        (0, 255, 255),
        4
    )


    # Calculate pinch distance
    pinch_distance = np.sqrt(

        (
            hand[4].x
            -
            hand[8].x
        ) ** 2

        +

        (
            hand[4].y
            -
            hand[8].y
        ) ** 2
    )


    if pinch_distance < 0.055:

        state = "CLOSING"

        state_color = (
            0,
            0,
            255
        )

    else:

        state = "OPEN"

        state_color = (
            0,
            255,
            0
        )


    midpoint = (

        int(
            (
                thumb[0]
                +
                index[0]
            )
            / 2
        ),

        int(
            (
                thumb[1]
                +
                index[1]
            )
            / 2
        )
    )


    x = max(
        10,
        midpoint[0] - 110
    )

    y = max(
        40,
        midpoint[1] - 45
    )


    cv2.putText(
        frame,
        f"{side.upper()} PINCH -> GRIPPER",
        (
            x,
            y
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"GRIPPER: {state}",
        (
            x,
            y + 25
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        state_color,
        2
    )


# =========================================================
# CAMERA
# =========================================================

camera = cv2.VideoCapture(0)

camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    1280
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    720
)


if not camera.isOpened():

    raise RuntimeError(
        "Could not open camera."
    )


# =========================================================
# RUN
# =========================================================

start_time = time.perf_counter()


with HolisticLandmarker.create_from_options(
    options
) as landmarker:


    while camera.isOpened():


        success, frame = (
            camera.read()
        )


        if not success:
            break


        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        mp_image = mp.Image(

            image_format=(
                mp.ImageFormat.SRGB
            ),

            data=rgb
        )


        timestamp_ms = int(

            (
                time.perf_counter()
                -
                start_time
            )

            *
            1000
        )


        result = (
            landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )
        )


        # Mirror only for display
        display = cv2.flip(
            frame,
            1
        )


        # ================================================
        # ARM TRACKING
        # ================================================

        if result.pose_landmarks:


            draw_arm(
                display,
                result.pose_landmarks,
                "Left",
                (0, 255, 0)
            )


            draw_arm(
                display,
                result.pose_landmarks,
                "Right",
                (255, 150, 0)
            )


        # ================================================
        # HAND TRACKING
        # ================================================

        draw_hand(
            display,
            result.left_hand_landmarks,
            "Left",
            (0, 255, 0)
        )


        draw_hand(
            display,
            result.right_hand_landmarks,
            "Right",
            (255, 150, 0)
        )


        # ================================================
        # EXPLANATION BOX
        # ================================================

        cv2.rectangle(
            display,
            (10, 10),
            (760, 115),
            (0, 0, 0),
            -1
        )


        cv2.putText(
            display,
            "HUMAN -> ALOHA CONTROL MAPPING",
            (20, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (0, 255, 255),
            2
        )


        cv2.putText(
            display,
            "Shoulder -> Elbow -> Wrist  =  Robot end-effector motion",
            (20, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1
        )


        cv2.putText(
            display,
            "Thumb + Index Pinch  =  Two-finger gripper control",
            (20, 96),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1
        )


        cv2.imshow(
            "Figure 3 - Human to ALOHA Mapping",
            display
        )


        key = (
            cv2.waitKey(1)
            &
            0xFF
        )


        if key == ord("q"):
            break


camera.release()

cv2.destroyAllWindows()