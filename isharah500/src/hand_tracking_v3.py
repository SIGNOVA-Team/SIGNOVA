"""Experimental hand-slot tracking with safer fallback assignment."""

import numpy as np


def track_hand_slots_v3(
    keypoints,
    max_distance=0.15,
    max_gap=15
):
    """Track detected hands while prioritizing available inactive slots."""

    hand_count = keypoints.shape[1]

    tracked = np.full_like(keypoints, np.nan)

    last_positions = np.full(
        (hand_count, 2), np.nan
    )

    last_seen = np.full(
        hand_count, -1, dtype=int
    )

    for frame_index, frame in enumerate(keypoints):

        detected_slots = np.flatnonzero(
            np.isfinite(frame[:, :2]).all(axis=1)
        )

        detections = frame[detected_slots]

        if len(detections) == 0:
            continue

        candidates = []

        # Stage 1: Match existing tracks.
        for detection_index, detection in enumerate(detections):

            for slot in range(hand_count):

                if last_seen[slot] == -1:
                    continue

                gap = frame_index - last_seen[slot]

                if not 0 < gap <= max_gap:
                    continue

                distance = np.linalg.norm(
                    detection[:2] - last_positions[slot]
                )

                if distance <= max_distance:

                    candidates.append(
                        (distance, detection_index, slot)
                    )

        matched_detections = set()
        matched_slots = set()

        for _, detection_index, slot in sorted(candidates):

            if (
                detection_index in matched_detections
                or slot in matched_slots
            ):
                continue

            tracked[frame_index, slot] = (
                detections[detection_index]
            )

            matched_detections.add(detection_index)
            matched_slots.add(slot)

        # Stage 2: Assign unmatched detections.
        for detection_index, detection in enumerate(detections):

            if detection_index in matched_detections:
                continue

            free_slots = [
                slot
                for slot in range(hand_count)
                if slot not in matched_slots
            ]

            preferred_slot = int(
                detected_slots[detection_index]
            )

            unused_slots = [
                slot for slot in free_slots
                if last_seen[slot] == -1
            ]

            expired_slots = [
                slot for slot in free_slots
                if last_seen[slot] != -1
                and frame_index - last_seen[slot] > max_gap
            ]

            if unused_slots:

                assigned_slot = (
                    preferred_slot
                    if preferred_slot in unused_slots
                    else unused_slots[0]
                )

            elif expired_slots:

                assigned_slot = (
                    preferred_slot
                    if preferred_slot in expired_slots
                    else expired_slots[0]
                )

            else:
              assigned_slot = min(
                free_slots,
                key=lambda slot: (
                  last_seen[slot],
                  np.linalg.norm(
                    detection[:2] - last_positions[slot]
            )
        )
    )

            tracked[frame_index, assigned_slot] = detection

            matched_slots.add(assigned_slot)
            matched_detections.add(detection_index)

        # Stage 3: Update tracking state.
        for slot in matched_slots:

            last_positions[slot] = (
                tracked[frame_index, slot, :2]
            )

            last_seen[slot] = frame_index

    return tracked